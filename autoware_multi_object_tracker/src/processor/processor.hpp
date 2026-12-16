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

#ifndef PROCESSOR__PROCESSOR_HPP_
#define PROCESSOR__PROCESSOR_HPP_

#include "autoware/multi_object_tracker/tracker/model/tracker_base.hpp"

#include <rclcpp/rclcpp.hpp>

#include "autoware_perception_msgs/msg/detected_objects.hpp"
#include "autoware_perception_msgs/msg/tracked_objects.hpp"

#include <list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace autoware::multi_object_tracker
{
// [T4-RADA eval] one record per deleted tracker, for logging only
struct DeletionRecord
{
  std::string uuid_hex;
  std::uint8_t label;
  double creation_time;          // [s]
  double last_measurement_time;  // [s]
  double deletion_time;          // [s]
  int total_measurement_count;
  int total_no_measurement_count;
  double survival_limit;  // [s] survival time in force at deletion (timeout deletions)
  std::string reason;     // "timeout" or "overlap"
};

// [T4-RADA eval] one confident track at one publish instant (logging only)
struct PublishRecord
{
  std::string uuid_hex;
  double elapsed_since_measurement;  // [s] publish time - last measurement time
  int total_measurement_count;
  int total_no_measurement_count;
  bool published;  // false if the publish gate withheld it
};

class TrackerProcessor
{
public:
  explicit TrackerProcessor(
    const std::map<std::uint8_t, std::string> & tracker_map, const size_t & channel_size);

  const std::list<std::shared_ptr<Tracker>> & getListTracker() const { return list_tracker_; }
  // tracker processes
  void predict(const rclcpp::Time & time);
  void update(
    const autoware_perception_msgs::msg::DetectedObjects & detected_objects,
    const geometry_msgs::msg::Transform & self_transform,
    const std::unordered_map<int, int> & direct_assignment, const uint & channel_index);
  void spawn(
    const autoware_perception_msgs::msg::DetectedObjects & detected_objects,
    const geometry_msgs::msg::Transform & self_transform,
    const std::unordered_map<int, int> & reverse_assignment, const uint & channel_index);
  void prune(const rclcpp::Time & time);

  // output
  bool isConfidentTracker(const std::shared_ptr<Tracker> & tracker) const;
  void getTrackedObjects(
    const rclcpp::Time & time,
    autoware_perception_msgs::msg::TrackedObjects & tracked_objects) const;
  void getTentativeObjects(
    const rclcpp::Time & time,
    autoware_perception_msgs::msg::TrackedObjects & tentative_objects) const;

  void getExistenceProbabilities(std::vector<std::vector<float>> & existence_vectors) const;

  // [T4-RADA eval] Adaptive Track Survival settings.
  //   ats_mode "linear" (published ATS): T = t_min + (t_max - t_min) * R
  //   ats_mode "fixed"  (Autoware baseline / control): T = fixed_time
  //   R = N_m / (N_m + N_mm + 1)
  void setSurvivalParameters(
    const std::string & ats_mode, const double t_min, const double t_max, const double fixed_time)
  {
    ats_mode_ = ats_mode;
    ats_t_min_ = t_min;
    ats_t_max_ = t_max;
    ats_fixed_time_ = fixed_time;
  }
  // [T4-RADA eval] deletion records collected since the last call; the caller clears them
  std::vector<DeletionRecord> & getDeletionRecords() { return deletion_records_; }

  // [T4-RADA eval] publish gate. A confident track is published only if it was measured
  //   within the last max_coast seconds. It changes ONLY what is published: association,
  //   survival and deletion are untouched, so a withheld (coasting) track can still be
  //   re-associated and keeps its ID. max_coast < 0 disables the gate (Autoware default).
  void setPublishGate(const double max_coast) { publish_max_coast_ = max_coast; }
  double getPublishGate() const { return publish_max_coast_; }
  // [T4-RADA eval] every confident track at this instant, with its gate decision
  void getPublishRecords(const rclcpp::Time & time, std::vector<PublishRecord> & records) const;

private:
  std::map<std::uint8_t, std::string> tracker_map_;
  std::list<std::shared_ptr<Tracker>> list_tracker_;
  const size_t channel_size_;

  // parameters
  float max_elapsed_time_;            // [s]
  float min_iou_;                     // [ratio]
  float min_iou_for_unknown_object_;  // [ratio]
  double distance_threshold_;         // [m]
  int confident_count_threshold_;     // [count]

  // [T4-RADA eval] survival settings. Defaults reproduce the published ATS (1 s + 2 s * R).
  std::string ats_mode_{"linear"};
  double ats_t_min_{1.0};
  double ats_t_max_{3.0};
  double ats_fixed_time_{1.0};
  std::vector<DeletionRecord> deletion_records_;
  double publish_max_coast_{-1.0};  // [s] < 0: gate disabled
  bool passesPublishGate(const std::shared_ptr<Tracker> & tracker, const rclcpp::Time & time) const;
  void recordDeletion(
    const std::shared_ptr<Tracker> & tracker, const rclcpp::Time & time,
    const double survival_limit, const std::string & reason);

  void removeOldTracker(const rclcpp::Time & time);
  void removeOverlappedTracker(const rclcpp::Time & time);
  std::shared_ptr<Tracker> createNewTracker(
    const autoware_perception_msgs::msg::DetectedObject & object, const rclcpp::Time & time,
    const geometry_msgs::msg::Transform & self_transform, const uint & channel_index) const;
};

}  // namespace autoware::multi_object_tracker

#endif  // PROCESSOR__PROCESSOR_HPP_
