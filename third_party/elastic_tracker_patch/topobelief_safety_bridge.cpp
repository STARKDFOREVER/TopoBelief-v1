// =========================================================================
// TopoBelief <-> Elastic-Tracker C++ Safety Bridge (EN / 中文)
// EN: Minimal-invasive ROS1 C++ bridge forwarding strategic trajectories
//     from TopoBelief (20-30 Hz) into the deterministic safety executor.
// 中文：最小侵入式 ROS1 C++ 安全桥接节点，将 20-30 Hz 策略轨迹接入安全执行器。
// =========================================================================
/**
 * @file topobelief_safety_bridge.cpp
 * @brief Minimal-invasive C++ ROS1 safety bridge connecting Python TopoBelief
 *        (/topobelief/strategic_traj & /topobelief/strategic_goal) to
 *        ZJU-FAST-Lab/Elastic-Tracker's deterministic MINCO + DecompROS SFC planner.
 *
 * Design Philosophy (Section 3.3 Dual-Process Architecture):
 *   - Python TopoBelief operates at 20-30 Hz and proposes strategic trajectories / goals
 *     maximizing expected topological visibility over coupled scene-target beliefs.
 *   - Elastic-Tracker remains the SOLE deterministic safety authority: this bridge
 *     forwards validated strategic vantage goals into Elastic-Tracker's target/goal
 *     interface, monitors real-time voxel occupancy / ESDF clearance from mapping, and
 *     triggers Elastic-Tracker's local MINCO replanning or safe hover fallback if a
 *     strategic waypoint violates hard collision clearance.
 */

#include <cmath>
#include <mutex>
#include <string>
#include <vector>

#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>

class TopoBeliefElasticSafetyBridge {
public:
  explicit TopoBeliefElasticSafetyBridge(ros::NodeHandle &nh) : nh_(nh) {
    nh_.param<std::string>("strategic_goal_topic", strategic_goal_topic_,
                           "/topobelief/strategic_goal");
    nh_.param<std::string>("strategic_traj_topic", strategic_traj_topic_,
                           "/topobelief/strategic_traj");
    nh_.param<std::string>("drone_odom_topic", drone_odom_topic_,
                           "/drone_0_visual_slam/odom");
    nh_.param<std::string>("local_map_topic", local_map_topic_,
                           "/drone_0_pcl_render_node/cloud");
    nh_.param<std::string>("elastic_goal_topic", elastic_goal_topic_,
                           "/move_base_simple/goal");
    nh_.param<std::string>("elastic_triger_topic", elastic_triger_topic_,
                           "/triger");
    nh_.param<double>("safety_radius", safety_radius_, 0.45);
    nh_.param<double>("min_z", min_z_, 0.4);
    nh_.param<double>("max_z", max_z_, 4.5);
    nh_.param<double>("watchdog_timeout_s", watchdog_timeout_s_, 0.5);

    pub_elastic_goal_ =
        nh_.advertise<geometry_msgs::PoseStamped>(elastic_goal_topic_, 1);
    pub_elastic_triger_ =
        nh_.advertise<geometry_msgs::PoseStamped>(elastic_triger_topic_, 1);

    sub_goal_ = nh_.subscribe(strategic_goal_topic_, 1,
                              &TopoBeliefElasticSafetyBridge::cbStrategicGoal, this);
    sub_traj_ = nh_.subscribe(strategic_traj_topic_, 1,
                              &TopoBeliefElasticSafetyBridge::cbStrategicTraj, this);
    sub_odom_ = nh_.subscribe(drone_odom_topic_, 1,
                              &TopoBeliefElasticSafetyBridge::cbDroneOdom, this);
    sub_cloud_ = nh_.subscribe(local_map_topic_, 1,
                               &TopoBeliefElasticSafetyBridge::cbLocalCloud, this);

    timer_ = nh_.createTimer(ros::Duration(0.05),
                             &TopoBeliefElasticSafetyBridge::onWatchdogTimer, this);

    ROS_INFO("[TopoBeliefSafetyBridge] Ready. Bridging %s -> %s (safety_radius=%.2fm)",
             strategic_traj_topic_.c_str(), elastic_goal_topic_.c_str(), safety_radius_);
  }

private:
  struct Point3 {
    double x, y, z;
  };

  void cbDroneOdom(const nav_msgs::Odometry::ConstPtr &msg) {
    std::lock_guard<std::mutex> lock(mtx_);
    drone_pos_ = {msg->pose.pose.position.x, msg->pose.pose.position.y,
                  msg->pose.pose.position.z};
    has_odom_ = true;
  }

  void cbLocalCloud(const sensor_msgs::PointCloud2::ConstPtr &msg) {
    std::vector<Point3> pts;
    pts.reserve(msg->width * msg->height);
    sensor_msgs::PointCloud2ConstIterator<float> iter_x(*msg, "x");
    sensor_msgs::PointCloud2ConstIterator<float> iter_y(*msg, "y");
    sensor_msgs::PointCloud2ConstIterator<float> iter_z(*msg, "z");
    for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
      if (std::isfinite(*iter_x) && std::isfinite(*iter_y) && std::isfinite(*iter_z)) {
        pts.push_back({static_cast<double>(*iter_x), static_cast<double>(*iter_y),
                       static_cast<double>(*iter_z)});
      }
    }
    std::lock_guard<std::mutex> lock(mtx_);
    local_obstacles_.swap(pts);
  }

  bool isPointSafeLocked(const Point3 &p) const {
    if (p.z < min_z_ || p.z > max_z_) {
      return false;
    }
    const double r2 = safety_radius_ * safety_radius_;
    for (const auto &obs : local_obstacles_) {
      const double dx = p.x - obs.x;
      const double dy = p.y - obs.y;
      const double dz = p.z - obs.z;
      if (dx * dx + dy * dy + dz * dz < r2) {
        return false;
      }
    }
    return true;
  }

  void forwardGoal(const geometry_msgs::PoseStamped &goal_msg) {
    if (!triggered_) {
      // Auto-trigger Elastic-Tracker planning FSM once strategic guidance arrives
      pub_elastic_triger_.publish(goal_msg);
      triggered_ = true;
    }
    pub_elastic_goal_.publish(goal_msg);
  }

  void cbStrategicTraj(const nav_msgs::Path::ConstPtr &msg) {
    if (msg->poses.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    last_cmd_time_ = ros::Time::now();

    // Select the farthest safe lookahead waypoint along the strategic spline
    int best_idx = -1;
    for (int i = static_cast<int>(msg->poses.size()) - 1; i >= 0; --i) {
      const auto &p = msg->poses[i].pose.position;
      if (isPointSafeLocked({p.x, p.y, p.z})) {
        best_idx = i;
        break;
      }
    }

    if (best_idx >= 0) {
      forwardGoal(msg->poses[best_idx]);
    } else if (has_odom_) {
      // All strategic waypoints obstructed in real local depth -> safe hover
      geometry_msgs::PoseStamped hover;
      hover.header.stamp = ros::Time::now();
      hover.header.frame_id = "world";
      hover.pose.position.x = drone_pos_.x;
      hover.pose.position.y = drone_pos_.y;
      hover.pose.position.z = std::max(min_z_, std::min(max_z_, drone_pos_.z));
      hover.pose.orientation.w = 1.0;
      pub_elastic_goal_.publish(hover);
      ROS_WARN_THROTTLE(1.0,
                        "[TopoBeliefSafetyBridge] Strategic path obstructed; commanding safe hover.");
    }
  }

  void cbStrategicGoal(const geometry_msgs::PoseStamped::ConstPtr &msg) {
    std::lock_guard<std::mutex> lock(mtx_);
    last_cmd_time_ = ros::Time::now();
    const auto &p = msg->pose.position;
    if (isPointSafeLocked({p.x, p.y, p.z})) {
      forwardGoal(*msg);
    }
  }

  void onWatchdogTimer(const ros::TimerEvent &) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!has_odom_ || last_cmd_time_.isZero()) {
      return;
    }
    if ((ros::Time::now() - last_cmd_time_).toSec() > watchdog_timeout_s_) {
      ROS_WARN_THROTTLE(2.0,
                        "[TopoBeliefSafetyBridge] Python TopoBelief watchdog timeout; holding hover.");
      geometry_msgs::PoseStamped hover;
      hover.header.stamp = ros::Time::now();
      hover.header.frame_id = "world";
      hover.pose.position.x = drone_pos_.x;
      hover.pose.position.y = drone_pos_.y;
      hover.pose.position.z = drone_pos_.z;
      hover.pose.orientation.w = 1.0;
      pub_elastic_goal_.publish(hover);
    }
  }

  ros::NodeHandle nh_;
  ros::Publisher pub_elastic_goal_;
  ros::Publisher pub_elastic_triger_;
  ros::Subscriber sub_goal_;
  ros::Subscriber sub_traj_;
  ros::Subscriber sub_odom_;
  ros::Subscriber sub_cloud_;
  ros::Timer timer_;

  std::string strategic_goal_topic_;
  std::string strategic_traj_topic_;
  std::string drone_odom_topic_;
  std::string local_map_topic_;
  std::string elastic_goal_topic_;
  std::string elastic_triger_topic_;
  double safety_radius_{0.45};
  double min_z_{0.4};
  double max_z_{4.5};
  double watchdog_timeout_s_{0.5};

  std::mutex mtx_;
  bool has_odom_{false};
  bool triggered_{false};
  Point3 drone_pos_{0.0, 0.0, 1.5};
  std::vector<Point3> local_obstacles_;
  ros::Time last_cmd_time_{0};
};

int main(int argc, char **argv) {
  ros::init(argc, argv, "topobelief_safety_bridge");
  ros::NodeHandle nh("~");
  TopoBeliefElasticSafetyBridge bridge(nh);
  ros::spin();
  return 0;
}
