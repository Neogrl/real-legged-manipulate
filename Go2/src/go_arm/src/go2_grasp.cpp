/*
 * 2025 Embodied Intelligence Challenge - pick-and-place reference code.
 * Copyright (c) 2025 Competition Committee.
 *
 * Provided exclusively for use during the competition. Any commercial use
 * or redistribution outside the event is prohibited.
 *
 * Released under the GNU General Public License (GPL). Modifications for
 * competition purposes are allowed but remain subject to this notice. The code
 * is supplied "as-is" without warranties, including merchantability or
 * fitness for a particular purpose.
 */

#include <ros/ros.h>
#include <std_msgs/Float64MultiArray.h>
#include <std_msgs/Float32.h>
#include <std_msgs/Bool.h>
#include <geometry_msgs/PoseStamped.h>
#include <cmath>
#include <mutex>
#include <thread>
#include <atomic>

class PickAndPlaceNode
{
public:
    explicit PickAndPlaceNode(ros::NodeHandle &nh);

private:
    void endEffectorCallback(const geometry_msgs::PoseStamped::ConstPtr &msg);
    void arrayCallback(const std_msgs::Float64MultiArray::ConstPtr &msg);
    void flashlightCallback(const geometry_msgs::PoseStamped::ConstPtr &msg);

    void publishPose(const geometry_msgs::PoseStamped &ps, const std::string &tag);
    void publishTarget(const geometry_msgs::PoseStamped &ps);
    void setGripper(float width);                    
    bool waitForPosition(const geometry_msgs::PoseStamped &target, double tol = 0.02);
    void doPick(geometry_msgs::PoseStamped target);
    static double distance(const geometry_msgs::PoseStamped &a,
                           const geometry_msgs::PoseStamped &b);

    ros::NodeHandle nh_;
    ros::Publisher  ee_pub_, ee_world_pub_, grip_pub_, result_pub_;
    ros::Subscriber ee_sub_,  obj_sub_, flash_sub_;

    geometry_msgs::PoseStamped home_, cur_;
    std::atomic<bool> busy_{false}, got_pose_{false};
    std::atomic<float> grip_width_{0.06f};           
    const float kOpen = 0.06f;                        
    const float kClose = 0.005f; 
    std::atomic<bool> home_ready_{false}; // add flag                 
    std::mutex mtx_;
};

static const auto MAKE_HOME = []{
    geometry_msgs::PoseStamped p;
    p.header.frame_id = "base_link";
    p.pose.position.x = -0.02943485;
    p.pose.position.y =  0.24787514;
    p.pose.position.z =  0.27064234;
    p.pose.orientation.x = -0.1222970;
    p.pose.orientation.y =  0.1224853;
    p.pose.orientation.z = -0.6964485;
    p.pose.orientation.w = -0.6964196;
    return p;
}();

PickAndPlaceNode::PickAndPlaceNode(ros::NodeHandle &nh): nh_(nh)
{
    ee_pub_   = nh_.advertise<geometry_msgs::PoseStamped>("/end_effector/target_pose", 10);  // Publisher: forward target pose to the sim
    ee_world_pub_ = nh_.advertise<geometry_msgs::PoseStamped>("/end_effector/target_pose_world", 10);
    grip_pub_ = nh_.advertise<std_msgs::Float32>("/gripper/target", 10);
    result_pub_=nh_.advertise<std_msgs::Bool>("/pick_place_result", 1, true);

    ee_sub_  = nh_.subscribe("/end_effector/pose", 10,
                             &PickAndPlaceNode::endEffectorCallback, this);
    obj_sub_ = nh_.subscribe("/arm_end_pose_quaternion", 10,
                             &PickAndPlaceNode::arrayCallback, this);
    flash_sub_ = nh_.subscribe("/flashlight/world_pose", 10,
                              &PickAndPlaceNode::flashlightCallback, this);
    ros::Duration(1.0).sleep();
    setGripper(kOpen);
    ROS_INFO("Initialization complete, gripper opened %.2f cm", kOpen * 100);
    home_ = MAKE_HOME;
    home_.header.stamp = ros::Time::now();
    busy_ = true;
    home_ready_ = false;
    publishPose(home_, "Startup -> back to Home");
    bool reached = waitForPosition(home_);
    home_ready_ = reached;
    busy_ = false;
}

void PickAndPlaceNode::setGripper(float width)
{
    width = std::clamp(width, 0.001f, 0.06f);
    grip_width_ = width;
    std_msgs::Float32 msg;
    msg.data = width;
    grip_pub_.publish(msg);
}

void PickAndPlaceNode::endEffectorCallback(const geometry_msgs::PoseStamped::ConstPtr &msg)
{
    std::lock_guard<std::mutex> lock(mtx_);
    cur_ = *msg;
    got_pose_ = true;
}

void PickAndPlaceNode::arrayCallback(const std_msgs::Float64MultiArray::ConstPtr &msg)
{
    if (msg->data.size() < 7 || busy_) return;

    busy_ = true;
    geometry_msgs::PoseStamped target;
    target.header.frame_id = "base_link";
    target.header.stamp = ros::Time::now();
    target.pose.position.x = msg->data[0];
    target.pose.position.y = msg->data[1];
    target.pose.position.z = msg->data[2];
    target.pose.orientation.x = msg->data[3];
    target.pose.orientation.y = msg->data[4];
    target.pose.orientation.z = msg->data[5];
    target.pose.orientation.w = msg->data[6];

    std::thread(&PickAndPlaceNode::doPick, this, target).detach();
}

void PickAndPlaceNode::flashlightCallback(const geometry_msgs::PoseStamped::ConstPtr &msg)
{
    if (!msg || !home_ready_.load()) return;
    geometry_msgs::PoseStamped target = *msg;
    target.header.frame_id = "world";
    target.header.stamp = ros::Time::now();
    if (!busy_) {
        publishPose(target,"get flashlight");
    }
}


void PickAndPlaceNode::publishPose(const geometry_msgs::PoseStamped &ps, const std::string &tag)
{
    publishTarget(ps);
    ROS_INFO("%s -> [x=%.3f, y=%.3f, z=%.3f]", tag.c_str(),
             ps.pose.position.x, ps.pose.position.y, ps.pose.position.z);
}

void PickAndPlaceNode::publishTarget(const geometry_msgs::PoseStamped &ps)
{
    const std::string frame = ps.header.frame_id;
    if (frame == "world") {
        ee_world_pub_.publish(ps);
    } else {
        ee_pub_.publish(ps);
    }
}

double PickAndPlaceNode::distance(const geometry_msgs::PoseStamped &a,
                                  const geometry_msgs::PoseStamped &b)
{
    double dx = a.pose.position.x - b.pose.position.x;
    double dy = a.pose.position.y - b.pose.position.y;
    double dz = a.pose.position.z - b.pose.position.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

bool PickAndPlaceNode::waitForPosition(const geometry_msgs::PoseStamped &target,
                                       double tol)
{
    ros::Rate rate(50);
    while (ros::ok()) {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (got_pose_ && distance(cur_, target) <= tol) return true;
        }
        auto retry = target;
        retry.header.stamp = ros::Time::now();
        publishTarget(retry);
        rate.sleep();
    }
    return false;
}

void PickAndPlaceNode::doPick(geometry_msgs::PoseStamped target)
{
    home_.header.stamp = ros::Time::now();
    publishPose(home_, "Return to Home pose (pre-grasp)");
    waitForPosition(home_);

    geometry_msgs::PoseStamped approach = target;
    approach.pose.position.z += 0.10;
    approach.header.stamp = ros::Time::now();
    publishPose(approach, "Approach");
    waitForPosition(approach);

    target.header.stamp = ros::Time::now();
    publishPose(target, "Descent");
    waitForPosition(target);

    setGripper(kClose);          
    ros::Duration(0.8).sleep();

    home_.header.stamp = ros::Time::now();
    publishPose(home_, "Return to Home pose (post-grasp)");
    waitForPosition(home_);

    std_msgs::Bool res; res.data = true;
    result_pub_.publish(res);
    busy_ = false;
    ROS_INFO("Pick sequence complete");
}

int main(int argc, char **argv)
{
    setlocale(LC_ALL, "");
    ros::init(argc, argv, "pick_and_place_node");
    ros::AsyncSpinner spinner(2); spinner.start();

    ros::NodeHandle nh;
    PickAndPlaceNode node(nh);

    ros::waitForShutdown();
    return 0;
}


