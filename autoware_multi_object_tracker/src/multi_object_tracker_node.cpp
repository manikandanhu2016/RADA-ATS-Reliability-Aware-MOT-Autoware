// Copyright 2020 Tier IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//
#define EIGEN_MPL2_ONLY

#include "multi_object_tracker_node.hpp"

#include "autoware/multi_object_tracker/utils/utils.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <boost/optional.hpp>

#include <glog/logging.h>
#include <tf2_ros/create_timer_interface.h>
#include <tf2_ros/create_timer_ros.h>

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <stdexcept>
#include <iterator>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
// Function to get the transform between two frames
boost::optional<geometry_msgs::msg::Transform> getTransformAnonymous(
  const tf2_ros::Buffer & tf_buffer, const std::string & source_frame_id,
  const std::string & target_frame_id, const rclcpp::Time & time)
{
  try {
    // Check if the frames are ready
    std::string errstr;  // This argument prevents error msg from being displayed in the terminal.
    if (!tf_buffer.canTransform(
          target_frame_id, source_frame_id, tf2::TimePointZero, tf2::Duration::zero(), &errstr)) {
      return boost::none;
    }

    // Lookup the transform
    geometry_msgs::msg::TransformStamped self_transform_stamped;
    self_transform_stamped = tf_buffer.lookupTransform(
      /*target*/ target_frame_id, /*src*/ source_frame_id, time,
      rclcpp::Duration::from_seconds(0.5));
    return self_transform_stamped.transform;
  } catch (tf2::TransformException & ex) {
    RCLCPP_WARN_STREAM(rclcpp::get_logger("multi_object_tracker"), ex.what());
    return boost::none;
  }
}

}  // namespace

namespace autoware::multi_object_tracker
{
using Label = autoware_perception_msgs::msg::ObjectClassification;

MultiObjectTracker::MultiObjectTracker(const rclcpp::NodeOptions & node_options)
: rclcpp::Node("multi_object_tracker", node_options),
  tf_buffer_(this->get_clock()),
  tf_listener_(tf_buffer_),
  last_published_time_(this->now())
{
  // glog for debug
  if (!google::IsGoogleLoggingInitialized()) {
    google::InitGoogleLogging("multi_object_tracker");
    google::InstallFailureSignalHandler();
  }

  // Get parameters
  double publish_rate = declare_parameter<double>("publish_rate");  // [hz]
  world_frame_id_ = declare_parameter<std::string>("world_frame_id");
  bool enable_delay_compensation{declare_parameter<bool>("enable_delay_compensation")};

  declare_parameter("selected_input_channels", std::vector<std::string>());
  std::vector<std::string> selected_input_channels =
    get_parameter("selected_input_channels").as_string_array();

  // ROS interface - Publisher
  tracked_objects_pub_ = create_publisher<TrackedObjects>("output", rclcpp::QoS{1});

  // ROS interface - Input channels
  // Get input channels
  std::vector<std::string> input_topic_names;
  std::vector<std::string> input_names_long;
  std::vector<std::string> input_names_short;
  std::vector<bool> input_is_spawn_enabled;

  if (selected_input_channels.empty()) {
    RCLCPP_ERROR(this->get_logger(), "No input topics are specified.");
    return;
  }

  for (const auto & selected_input_channel : selected_input_channels) {
    // required parameters, no default value
    const std::string input_topic_name =
      declare_parameter<std::string>("input_channels." + selected_input_channel + ".topic");
    input_topic_names.push_back(input_topic_name);

    // required parameter, but can set a default value
    const bool spawn_enabled = declare_parameter<bool>(
      "input_channels." + selected_input_channel + ".can_spawn_new_tracker", true);
    input_is_spawn_enabled.push_back(spawn_enabled);

    // optional parameters
    const std::string default_name = selected_input_channel;
    const std::string name_long = declare_parameter<std::string>(
      "input_channels." + selected_input_channel + ".optional.name", default_name);
    input_names_long.push_back(name_long);

    const std::string default_name_short = selected_input_channel.substr(0, 3);
    const std::string name_short = declare_parameter<std::string>(
      "input_channels." + selected_input_channel + ".optional.short_name", default_name_short);
    input_names_short.push_back(name_short);
  }

  input_channel_size_ = input_topic_names.size();
  input_channels_.resize(input_channel_size_);

  for (size_t i = 0; i < input_channel_size_; i++) {
    input_channels_[i].input_topic = input_topic_names[i];
    input_channels_[i].long_name = input_names_long[i];
    input_channels_[i].short_name = input_names_short[i];
    input_channels_[i].is_spawn_enabled = input_is_spawn_enabled[i];
  }

  // [T4-RADA eval] evaluation parameters (defaults keep normal Autoware behaviour)
  eval_direct_input_ = declare_parameter<bool>("eval.direct_input", false);
  eval_log_dir_ = declare_parameter<std::string>("eval.log_dir", "");

  // Initialize input manager
  input_manager_ = std::make_unique<InputManager>(*this);
  if (!eval_direct_input_) {
    input_manager_->init(input_channels_);  // Initialize input manager, set subscriptions
    input_manager_->setTriggerFunction(
      std::bind(&MultiObjectTracker::onTrigger, this));  // Set trigger function
  } else {
    if (input_channel_size_ != 1) {
      throw std::invalid_argument("eval.direct_input supports exactly one input channel");
    }
    detected_object_sub_ = create_subscription<DetectedObjects>(
      input_channels_.at(0).input_topic, rclcpp::QoS{100}.reliable(),
      std::bind(&MultiObjectTracker::onDirectInput, this, std::placeholders::_1));
    RCLCPP_INFO(
      get_logger(), "[T4-RADA eval] direct input mode on topic %s",
      input_channels_.at(0).input_topic.c_str());
  }

  // Create tf timer
  auto cti = std::make_shared<tf2_ros::CreateTimerROS>(
    this->get_node_base_interface(), this->get_node_timers_interface());
  tf_buffer_.setCreateTimerInterface(cti);

  // Create ROS time based timer.
  // If the delay compensation is enabled, the timer is used to publish the output at the correct
  // time.
  if (enable_delay_compensation) {
    publisher_period_ = 1.0 / publish_rate;    // [s]
    constexpr double timer_multiplier = 20.0;  // 20 times frequent for publish timing check
    const auto timer_period = rclcpp::Rate(publish_rate * timer_multiplier).period();
    publish_timer_ = rclcpp::create_timer(
      this, get_clock(), timer_period, std::bind(&MultiObjectTracker::onTimer, this));
  }

  // Initialize processor
  {
    std::map<std::uint8_t, std::string> tracker_map;
    tracker_map.insert(
      std::make_pair(Label::CAR, this->declare_parameter<std::string>("car_tracker")));
    tracker_map.insert(
      std::make_pair(Label::TRUCK, this->declare_parameter<std::string>("truck_tracker")));
    tracker_map.insert(
      std::make_pair(Label::BUS, this->declare_parameter<std::string>("bus_tracker")));
    tracker_map.insert(
      std::make_pair(Label::TRAILER, this->declare_parameter<std::string>("trailer_tracker")));
    tracker_map.insert(std::make_pair(
      Label::PEDESTRIAN, this->declare_parameter<std::string>("pedestrian_tracker")));
    tracker_map.insert(
      std::make_pair(Label::BICYCLE, this->declare_parameter<std::string>("bicycle_tracker")));
    tracker_map.insert(std::make_pair(
      Label::MOTORCYCLE, this->declare_parameter<std::string>("motorcycle_tracker")));

    processor_ = std::make_unique<TrackerProcessor>(tracker_map, input_channel_size_);

    // [T4-RADA eval] Adaptive Track Survival. Defaults reproduce the published ATS.
    const std::string ats_mode = declare_parameter<std::string>("ats.mode", "linear");
    const double ats_t_min = declare_parameter<double>("ats.t_min", 1.0);
    const double ats_t_max = declare_parameter<double>("ats.t_max", 3.0);
    const double ats_fixed_time = declare_parameter<double>("ats.fixed_time", 1.0);
    if (ats_mode != "linear" && ats_mode != "fixed") {
      throw std::invalid_argument("ats.mode must be 'linear' or 'fixed'");
    }
    processor_->setSurvivalParameters(ats_mode, ats_t_min, ats_t_max, ats_fixed_time);
    RCLCPP_INFO(
      get_logger(), "[T4-RADA eval] ats.mode=%s t_min=%.3f t_max=%.3f fixed_time=%.3f",
      ats_mode.c_str(), ats_t_min, ats_t_max, ats_fixed_time);

    // [T4-RADA eval] publish gate; -1 (default) disables it, as in Autoware
    const double publish_max_coast = declare_parameter<double>("eval.publish_max_coast", -1.0);
    processor_->setPublishGate(publish_max_coast);
    RCLCPP_INFO(get_logger(), "[T4-RADA eval] eval.publish_max_coast=%.3f", publish_max_coast);
  }

  // Data association initialization
  {
    const auto tmp = this->declare_parameter<std::vector<int64_t>>("can_assign_matrix");
    const std::vector<int> can_assign_matrix(tmp.begin(), tmp.end());
    const auto max_dist_matrix = this->declare_parameter<std::vector<double>>("max_dist_matrix");
    const auto max_area_matrix = this->declare_parameter<std::vector<double>>("max_area_matrix");
    const auto min_area_matrix = this->declare_parameter<std::vector<double>>("min_area_matrix");
    const auto max_rad_matrix = this->declare_parameter<std::vector<double>>("max_rad_matrix");
    const auto min_iou_matrix = this->declare_parameter<std::vector<double>>("min_iou_matrix");

    association_ = std::make_unique<DataAssociation>(
      can_assign_matrix, max_dist_matrix, max_area_matrix, min_area_matrix, max_rad_matrix,
      min_iou_matrix);

    // [T4-RADA eval] RADA weights. Defaults reproduce the published RADA (0.60/0.20/0.20).
    const double w_dist = declare_parameter<double>("rada.w_dist", 0.60);
    const double w_rel = declare_parameter<double>("rada.w_rel", 0.20);
    const double w_exist = declare_parameter<double>("rada.w_exist", 0.20);
    association_->setRadaWeights(w_dist, w_rel, w_exist);
    RCLCPP_INFO(
      get_logger(), "[T4-RADA eval] rada.w_dist=%.3f w_rel=%.3f w_exist=%.3f", w_dist, w_rel,
      w_exist);
  }

  // [T4-RADA eval] log files
  if (!eval_log_dir_.empty()) {
    std::filesystem::create_directories(eval_log_dir_);
    processed_log_.open(eval_log_dir_ + "/processed_frames.csv");
    deletion_log_.open(eval_log_dir_ + "/deletions.csv");
    publish_log_.open(eval_log_dir_ + "/published_log.csv");
    timing_log_.open(eval_log_dir_ + "/timing.csv");
    if (!processed_log_.is_open() || !deletion_log_.is_open() || !publish_log_.is_open() ||
        !timing_log_.is_open()) {
      throw std::runtime_error("cannot open log files in " + eval_log_dir_);
    }
    processed_log_ << "stamp_ns,status,n_measurements,n_trackers_before,n_assigned,"
                      "n_assigned_distance_only,n_assignment_changed,n_spawned,n_trackers_after\n";
    deletion_log_ << "uuid,label,creation_time,last_measurement_time,deletion_time,"
                     "total_measurement_count,total_no_measurement_count,survival_limit,reason\n";
    publish_log_ << "stamp_ns,uuid,elapsed_since_measurement,total_measurement_count,"
                    "total_no_measurement_count,published\n";
    processed_log_ << std::setprecision(17);
    deletion_log_ << std::setprecision(17);
    publish_log_ << std::setprecision(17);
    timing_log_ << "stamp_ns,n_measurements,process_ms,publish_ms\n";
    timing_log_ << std::setprecision(9);
    eval_logging_ = true;
    RCLCPP_INFO(get_logger(), "[T4-RADA eval] logging to %s", eval_log_dir_.c_str());
  }

  // Debugger
  debugger_ = std::make_unique<TrackerDebugger>(*this, world_frame_id_);
  debugger_->setObjectChannels(input_names_short);
  published_time_publisher_ =
    std::make_unique<autoware::universe_utils::PublishedTimePublisher>(this);
}

void MultiObjectTracker::onTrigger()
{
  const rclcpp::Time current_time = this->now();
  // get objects from the input manager and run process
  ObjectsList objects_list;
  const bool is_objects_ready = input_manager_->getObjects(current_time, objects_list);
  if (!is_objects_ready) return;

  onMessage(objects_list);
  const rclcpp::Time latest_time(objects_list.back().second.header.stamp);

  // Publish objects if the timer is not enabled
  if (publish_timer_ == nullptr) {
    // if the delay compensation is disabled, publish the objects in the latest time
    publish(latest_time);
  } else {
    // Publish if the next publish time is close
    const double minimum_publish_interval = publisher_period_ * 0.70;  // 70% of the period
    const rclcpp::Time publish_time = this->now();
    if ((publish_time - last_published_time_).seconds() > minimum_publish_interval) {
      checkAndPublish(publish_time);
    }
  }
}

void MultiObjectTracker::onTimer()
{
  const rclcpp::Time current_time = this->now();

  // Check the publish period
  const auto elapsed_time = (current_time - last_published_time_).seconds();
  // If the elapsed time is over the period, publish objects with prediction
  constexpr double maximum_latency_ratio = 1.11;  // 11% margin
  const double maximum_publish_latency = publisher_period_ * maximum_latency_ratio;
  if (elapsed_time < maximum_publish_latency) return;

  // get objects from the input manager and run process
  ObjectsList objects_list;
  const bool is_objects_ready = input_manager_->getObjects(current_time, objects_list);
  if (is_objects_ready) {
    onMessage(objects_list);
  }

  // Publish
  checkAndPublish(current_time);
}

void MultiObjectTracker::onMessage(const ObjectsList & objects_list)
{
  const rclcpp::Time current_time = this->now();
  const rclcpp::Time oldest_time(objects_list.front().second.header.stamp);

  // process start
  debugger_->startMeasurementTime(this->now(), oldest_time);
  // run process for each DetectedObjects
  for (const auto & objects_data : objects_list) {
    runProcess(objects_data.second, objects_data.first);
  }
  // process end
  debugger_->endMeasurementTime(this->now());
}

bool MultiObjectTracker::runProcess(
  const DetectedObjects & input_objects_msg, const uint & channel_index)
{
  // Get the time of the measurement
  const rclcpp::Time measurement_time =
    rclcpp::Time(input_objects_msg.header.stamp, this->now().get_clock_type());

  // Get the transform of the self frame
  const auto self_transform =
    getTransformAnonymous(tf_buffer_, "base_link", world_frame_id_, measurement_time);
  if (!self_transform) {
    return false;
  }

  // Transform the objects to the world frame
  DetectedObjects transformed_objects;
  if (!object_recognition_utils::transformObjects(
        input_objects_msg, world_frame_id_, tf_buffer_, transformed_objects)) {
    return false;
  }

  /* prediction */
  processor_->predict(measurement_time);

  /* object association */
  std::unordered_map<int, int> direct_assignment, reverse_assignment;
  {
    const auto & list_tracker = processor_->getListTracker();
    const auto & detected_objects = transformed_objects;
    // global nearest neighbor
    Eigen::MatrixXd score_matrix = association_->calcScoreMatrix(
      detected_objects, list_tracker);  // row : tracker, col : measurement
    association_->assign(score_matrix, direct_assignment, reverse_assignment);

    // [T4-RADA eval] count assignments that differ from distance-only (baseline) matching
    // on the same gated pairs. Logging only: the tracker uses direct_assignment above.
    if (eval_logging_) {
      std::unordered_map<int, int> direct_d, reverse_d;
      association_->assign(association_->getLastDistanceOnlyMatrix(), direct_d, reverse_d);
      int n_changed = 0;
      const int n_trackers = static_cast<int>(list_tracker.size());
      for (int t = 0; t < n_trackers; ++t) {
        const auto a = direct_assignment.find(t);
        const auto b = direct_d.find(t);
        const bool in_a = a != direct_assignment.end();
        const bool in_b = b != direct_d.end();
        if (in_a != in_b || (in_a && in_b && a->second != b->second)) ++n_changed;
      }
      processed_log_ << rclcpp::Time(input_objects_msg.header.stamp).nanoseconds() << ",ok,"
                     << transformed_objects.objects.size() << "," << n_trackers << ","
                     << direct_assignment.size() << "," << direct_d.size() << "," << n_changed
                     << ",";
    }

    // Collect debug information - tracker list, existence probabilities, association results
    debugger_->collectObjectInfo(
      measurement_time, processor_->getListTracker(), channel_index, transformed_objects,
      direct_assignment, reverse_assignment);
  }

  /* tracker update */
  processor_->update(transformed_objects, *self_transform, direct_assignment, channel_index);

  /* tracker pruning */
  processor_->prune(measurement_time);

  /* spawn new tracker */
  // [T4-RADA eval] read the spawn flag from the channel list (identical to the input manager's
  // flag) so that it also works when the input manager is bypassed in direct input mode
  const size_t n_before_spawn = processor_->getListTracker().size();
  if (input_channels_.at(channel_index).is_spawn_enabled) {
    processor_->spawn(transformed_objects, *self_transform, reverse_assignment, channel_index);
  }
  if (eval_logging_) {
    const size_t n_after = processor_->getListTracker().size();
    processed_log_ << (n_after - n_before_spawn) << "," << n_after << "\n";
  }
  writeDeletionRecords();
  return true;
}

// [T4-RADA eval] direct input: process this message once and publish one output for it
void MultiObjectTracker::onDirectInput(const DetectedObjects::ConstSharedPtr msg)
{
  // [T4-RADA eval] wall-clock timing of the tracking step (predict, associate, update,
  //   spawn, prune) and of building/publishing the output; steady clock, logging only
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = runProcess(*msg, 0);
  const auto t1 = std::chrono::steady_clock::now();
  if (!ok && eval_logging_) {
    processed_log_ << rclcpp::Time(msg->header.stamp).nanoseconds()
                   << ",tf_fail," << msg->objects.size() << ",,,,,,\n";
  }
  if (eval_logging_) processed_log_.flush();
  publish(rclcpp::Time(msg->header.stamp, this->now().get_clock_type()));
  const auto t2 = std::chrono::steady_clock::now();
  if (eval_logging_) {
    timing_log_ << rclcpp::Time(msg->header.stamp).nanoseconds() << "," << msg->objects.size()
                << "," << std::chrono::duration<double, std::milli>(t1 - t0).count() << ","
                << std::chrono::duration<double, std::milli>(t2 - t1).count() << "\n";
    timing_log_.flush();
  }
}

// [T4-RADA eval] write and clear the processor's deletion records
void MultiObjectTracker::writeDeletionRecords()
{
  auto & records = processor_->getDeletionRecords();
  if (eval_logging_) {
    for (const auto & r : records) {
      deletion_log_ << r.uuid_hex << "," << static_cast<int>(r.label) << "," << r.creation_time
                    << "," << r.last_measurement_time << "," << r.deletion_time << ","
                    << r.total_measurement_count << "," << r.total_no_measurement_count << ","
                    << r.survival_limit << "," << r.reason << "\n";
    }
    deletion_log_.flush();
  }
  records.clear();
}

void MultiObjectTracker::checkAndPublish(const rclcpp::Time & time)
{
  /* tracker pruning*/
  processor_->prune(time);

  // Publish
  publish(time);

  // Update last published time
  last_published_time_ = this->now();
}

void MultiObjectTracker::publish(const rclcpp::Time & time) const
{
  debugger_->startPublishTime(this->now());
  const auto subscriber_count = tracked_objects_pub_->get_subscription_count() +
                                tracked_objects_pub_->get_intra_process_subscription_count();
  if (subscriber_count < 1) {
    return;
  }
  // Create output msg
  TrackedObjects output_msg, tentative_objects_msg;
  output_msg.header.frame_id = world_frame_id_;
  processor_->getTrackedObjects(time, output_msg);

  // [T4-RADA eval] log every confident track with its gate decision (logging only)
  if (eval_logging_) {
    std::vector<PublishRecord> records;
    processor_->getPublishRecords(time, records);
    const auto stamp_ns = time.nanoseconds();
    for (const auto & r : records) {
      publish_log_ << stamp_ns << "," << r.uuid_hex << "," << r.elapsed_since_measurement << ","
                   << r.total_measurement_count << "," << r.total_no_measurement_count << ","
                   << (r.published ? 1 : 0) << "\n";
    }
    publish_log_.flush();
  }

  // Publish
  tracked_objects_pub_->publish(output_msg);
  published_time_publisher_->publish_if_subscribed(tracked_objects_pub_, output_msg.header.stamp);

  // Publish debugger information if enabled
  debugger_->endPublishTime(this->now(), time);

  if (debugger_->shouldPublishTentativeObjects()) {
    TrackedObjects tentative_output_msg;
    tentative_output_msg.header.frame_id = world_frame_id_;
    processor_->getTentativeObjects(time, tentative_output_msg);
    debugger_->publishTentativeObjects(tentative_output_msg);
  }
  debugger_->publishObjectsMarkers();
}

}  // namespace autoware::multi_object_tracker

#include <rclcpp_components/register_node_macro.hpp>

RCLCPP_COMPONENTS_REGISTER_NODE(autoware::multi_object_tracker::MultiObjectTracker)
