// Copyright 2024 TIER IV, Inc.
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

#include "processor.hpp"

#include "autoware/multi_object_tracker/tracker/tracker.hpp"
#include "object_recognition_utils/object_recognition_utils.hpp"

#include "autoware_perception_msgs/msg/tracked_objects.hpp"

#include <iterator>

namespace autoware::multi_object_tracker
{

using Label = autoware_perception_msgs::msg::ObjectClassification;

TrackerProcessor::TrackerProcessor(
  const std::map<std::uint8_t, std::string> & tracker_map, const size_t & channel_size)
: tracker_map_(tracker_map), channel_size_(channel_size)
{
  // Set tracker lifetime parameters
  max_elapsed_time_ = 1.0;  // [s]

  // Set tracker overlap remover parameters
  min_iou_ = 0.1;                       // [ratio]
  min_iou_for_unknown_object_ = 0.001;  // [ratio]
  distance_threshold_ = 5.0;            // [m]

  // Set tracker confidence threshold
  confident_count_threshold_ = 3;  // [count]
}

void TrackerProcessor::predict(const rclcpp::Time & time)
{
  for (auto itr = list_tracker_.begin(); itr != list_tracker_.end(); ++itr) {
    (*itr)->predict(time);
  }
}

void TrackerProcessor::update(
  const autoware_perception_msgs::msg::DetectedObjects & detected_objects,
  const geometry_msgs::msg::Transform & self_transform,
  const std::unordered_map<int, int> & direct_assignment, const uint & channel_index)
{
  int tracker_idx = 0;
  const auto & time = detected_objects.header.stamp;
  for (auto tracker_itr = list_tracker_.begin(); tracker_itr != list_tracker_.end();
       ++tracker_itr, ++tracker_idx) {
    if (direct_assignment.find(tracker_idx) != direct_assignment.end()) {  // found
      const auto & associated_object =
        detected_objects.objects.at(direct_assignment.find(tracker_idx)->second);
      (*(tracker_itr))
        ->updateWithMeasurement(associated_object, time, self_transform, channel_index);
    } else {  // not found
      (*(tracker_itr))->updateWithoutMeasurement(time);
    }
  }
}

void TrackerProcessor::spawn(
  const autoware_perception_msgs::msg::DetectedObjects & detected_objects,
  const geometry_msgs::msg::Transform & self_transform,
  const std::unordered_map<int, int> & reverse_assignment, const uint & channel_index)
{
  const auto & time = detected_objects.header.stamp;
  for (size_t i = 0; i < detected_objects.objects.size(); ++i) {
    if (reverse_assignment.find(i) != reverse_assignment.end()) {  // found
      continue;
    }
    const auto & new_object = detected_objects.objects.at(i);
    std::shared_ptr<Tracker> tracker =
      createNewTracker(new_object, time, self_transform, channel_index);
    if (tracker) list_tracker_.push_back(tracker);
  }
}

std::shared_ptr<Tracker> TrackerProcessor::createNewTracker(
  const autoware_perception_msgs::msg::DetectedObject & object, const rclcpp::Time & time,
  const geometry_msgs::msg::Transform & self_transform, const uint & channel_index) const
{
  const std::uint8_t label = object_recognition_utils::getHighestProbLabel(object.classification);
  if (tracker_map_.count(label) != 0) {
    const auto tracker = tracker_map_.at(label);
    if (tracker == "bicycle_tracker")
      return std::make_shared<BicycleTracker>(
        time, object, self_transform, channel_size_, channel_index);
    if (tracker == "big_vehicle_tracker")
      return std::make_shared<BigVehicleTracker>(
        time, object, self_transform, channel_size_, channel_index);
    if (tracker == "multi_vehicle_tracker")
      return std::make_shared<MultipleVehicleTracker>(
        time, object, self_transform, channel_size_, channel_index);
    if (tracker == "normal_vehicle_tracker")
      return std::make_shared<NormalVehicleTracker>(
        time, object, self_transform, channel_size_, channel_index);
    if (tracker == "pass_through_tracker")
      return std::make_shared<PassThroughTracker>(
        time, object, self_transform, channel_size_, channel_index);
    if (tracker == "pedestrian_and_bicycle_tracker")
      return std::make_shared<PedestrianAndBicycleTracker>(
        time, object, self_transform, channel_size_, channel_index);
    if (tracker == "pedestrian_tracker")
      return std::make_shared<PedestrianTracker>(
        time, object, self_transform, channel_size_, channel_index);
  }
  return std::make_shared<UnknownTracker>(
    time, object, self_transform, channel_size_, channel_index);
}

void TrackerProcessor::prune(const rclcpp::Time & time)
{
  // Check tracker lifetime: if the tracker is old, delete it
  removeOldTracker(time);
  // Check tracker overlap: if the tracker is overlapped, delete the one with lower IOU
  removeOverlappedTracker(time);
}
// Original Autoware (fixed lifetime):
//   is_old = max_elapsed_time_ (1.0 s) < elapsed time since the last measurement
// Published ATS:
//   R = N_m / (N_m + N_mm + 1);  is_old = (1.0 + 2.0 * R) < elapsed time
// [T4-RADA eval] both are selectable; defaults reproduce the published ATS.
void TrackerProcessor::removeOldTracker(const rclcpp::Time & time)
{
  for (auto itr = list_tracker_.begin(); itr != list_tracker_.end(); ++itr) {
    double survival_limit = ats_fixed_time_;
    if (ats_mode_ == "linear") {
      const double reliability =
        static_cast<double>((*itr)->getTotalMeasurementCount()) /
        static_cast<double>(
          (*itr)->getTotalMeasurementCount() + (*itr)->getTotalNoMeasurementCount() + 1);
      survival_limit = ats_t_min_ + (ats_t_max_ - ats_t_min_) * reliability;
    }

    const bool is_old = survival_limit < (*itr)->getElapsedTimeFromLastUpdate(time);

    if (is_old) {
      recordDeletion(*itr, time, survival_limit, "timeout");
      auto erase_itr = itr;
      --itr;
      list_tracker_.erase(erase_itr);
    }
  }
}

// [T4-RADA eval] logging helper, does not change tracker behaviour
void TrackerProcessor::recordDeletion(
  const std::shared_ptr<Tracker> & tracker, const rclcpp::Time & time,
  const double survival_limit, const std::string & reason)
{
  DeletionRecord rec;
  const auto uuid = tracker->getUuidForLog();
  static const char * hex = "0123456789abcdef";
  rec.uuid_hex.reserve(32);
  for (const auto b : uuid.uuid) {
    rec.uuid_hex.push_back(hex[(b >> 4) & 0x0F]);
    rec.uuid_hex.push_back(hex[b & 0x0F]);
  }
  rec.label = tracker->getHighestProbLabel();
  rec.creation_time = tracker->getCreationTime().seconds();
  rec.last_measurement_time = tracker->getLastMeasurementTime().seconds();
  rec.deletion_time = time.seconds();
  rec.total_measurement_count = tracker->getTotalMeasurementCount();
  rec.total_no_measurement_count = tracker->getTotalNoMeasurementCount();
  rec.survival_limit = survival_limit;
  rec.reason = reason;
  deletion_records_.push_back(rec);
}
// This function removes overlapped trackers based on distance and IoU criteria
void TrackerProcessor::removeOverlappedTracker(const rclcpp::Time & time)
{
  // Iterate through the list of trackers
  for (auto itr1 = list_tracker_.begin(); itr1 != list_tracker_.end(); ++itr1) {
    autoware_perception_msgs::msg::TrackedObject object1;
    if (!(*itr1)->getTrackedObject(time, object1)) continue;

    // Compare the current tracker with the remaining trackers
    for (auto itr2 = std::next(itr1); itr2 != list_tracker_.end(); ++itr2) {
      autoware_perception_msgs::msg::TrackedObject object2;
      if (!(*itr2)->getTrackedObject(time, object2)) continue;

      // Calculate the distance between the two objects
      const double distance = std::hypot(
        object1.kinematics.pose_with_covariance.pose.position.x -
          object2.kinematics.pose_with_covariance.pose.position.x,
        object1.kinematics.pose_with_covariance.pose.position.y -
          object2.kinematics.pose_with_covariance.pose.position.y);

      // If the distance is too large, skip
      if (distance > distance_threshold_) {
        continue;
      }

      // Check the Intersection over Union (IoU) between the two objects
      const double min_union_iou_area = 1e-2;
      const auto iou = object_recognition_utils::get2dIoU(object1, object2, min_union_iou_area);
      const auto & label1 = (*itr1)->getHighestProbLabel();
      const auto & label2 = (*itr2)->getHighestProbLabel();
      bool should_delete_tracker1 = false;
      bool should_delete_tracker2 = false;

      // If both trackers are UNKNOWN, delete the younger tracker
      // If one side of the tracker is UNKNOWN, delete UNKNOWN objects
      if (label1 == Label::UNKNOWN || label2 == Label::UNKNOWN) {
        if (iou > min_iou_for_unknown_object_) {
          if (label1 == Label::UNKNOWN && label2 == Label::UNKNOWN) {
            if ((*itr1)->getTotalMeasurementCount() < (*itr2)->getTotalMeasurementCount()) {
              should_delete_tracker1 = true;
            } else {
              should_delete_tracker2 = true;
            }
          } else if (label1 == Label::UNKNOWN) {
            should_delete_tracker1 = true;
          } else if (label2 == Label::UNKNOWN) {
            should_delete_tracker2 = true;
          }
        }
      } else {  // If neither object is UNKNOWN, delete the younger tracker
        if (iou > min_iou_) {
          if ((*itr1)->getTotalMeasurementCount() < (*itr2)->getTotalMeasurementCount()) {
            should_delete_tracker1 = true;
          } else {
            should_delete_tracker2 = true;
          }
        }
      }

      // Delete the tracker
      if (should_delete_tracker1) {
        recordDeletion(*itr1, time, -1.0, "overlap");
        itr1 = list_tracker_.erase(itr1);
        --itr1;
        break;
      }
      if (should_delete_tracker2) {
        recordDeletion(*itr2, time, -1.0, "overlap");
        itr2 = list_tracker_.erase(itr2);
        --itr2;
      }
    }
  }
}

bool TrackerProcessor::isConfidentTracker(const std::shared_ptr<Tracker> & tracker) const
{
  // Confidence is determined by counting the number of measurements.
  // If the number of measurements is equal to or greater than the threshold, the tracker is
  // considered confident.
  return tracker->getTotalMeasurementCount() >= confident_count_threshold_;
}

void TrackerProcessor::getTrackedObjects(
  const rclcpp::Time & time, autoware_perception_msgs::msg::TrackedObjects & tracked_objects) const
{
  tracked_objects.header.stamp = time;
  for (const auto & tracker : list_tracker_) {
    // Skip if the tracker is not confident
    if (!isConfidentTracker(tracker)) continue;
    // [T4-RADA eval] publish gate (disabled by default)
    if (!passesPublishGate(tracker, time)) continue;
    // Get the tracked object, extrapolated to the given time
    autoware_perception_msgs::msg::TrackedObject tracked_object;
    if (tracker->getTrackedObject(time, tracked_object)) {
      tracked_objects.objects.push_back(tracked_object);
    }
  }
}

// [T4-RADA eval] publish gate: measured within the last publish_max_coast_ seconds.
//   A 1 microsecond tolerance absorbs floating-point error at the boundary.
bool TrackerProcessor::passesPublishGate(
  const std::shared_ptr<Tracker> & tracker, const rclcpp::Time & time) const
{
  if (publish_max_coast_ < 0.0) return true;
  return tracker->getElapsedTimeFromLastUpdate(time) <= publish_max_coast_ + 1e-6;
}

// [T4-RADA eval] logging helper, does not change tracker behaviour. Lists every confident
//   track that getTrackedObjects() would publish without the gate, with the gate decision.
void TrackerProcessor::getPublishRecords(
  const rclcpp::Time & time, std::vector<PublishRecord> & records) const
{
  static const char * hex = "0123456789abcdef";
  for (const auto & tracker : list_tracker_) {
    if (!isConfidentTracker(tracker)) continue;
    autoware_perception_msgs::msg::TrackedObject tracked_object;
    if (!tracker->getTrackedObject(time, tracked_object)) continue;
    PublishRecord rec;
    const auto uuid = tracker->getUuidForLog();
    rec.uuid_hex.reserve(32);
    for (const auto b : uuid.uuid) {
      rec.uuid_hex.push_back(hex[(b >> 4) & 0x0F]);
      rec.uuid_hex.push_back(hex[b & 0x0F]);
    }
    rec.elapsed_since_measurement = tracker->getElapsedTimeFromLastUpdate(time);
    rec.total_measurement_count = tracker->getTotalMeasurementCount();
    rec.total_no_measurement_count = tracker->getTotalNoMeasurementCount();
    rec.published = passesPublishGate(tracker, time);
    records.push_back(rec);
  }
}

void TrackerProcessor::getTentativeObjects(
  const rclcpp::Time & time,
  autoware_perception_msgs::msg::TrackedObjects & tentative_objects) const
{
  tentative_objects.header.stamp = time;
  for (const auto & tracker : list_tracker_) {
    if (!isConfidentTracker(tracker)) {
      autoware_perception_msgs::msg::TrackedObject tracked_object;
      if (tracker->getTrackedObject(time, tracked_object)) {
        tentative_objects.objects.push_back(tracked_object);
      }
    }
  }
}

}  // namespace autoware::multi_object_tracker
