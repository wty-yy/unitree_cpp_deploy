#include "utils/PolicyHeightMap.h"
#include <unitree/robot/channel/channel_publisher.hpp>
#include <thread>
#include <iostream>

int main() {
    unitree::robot::ChannelFactory::Instance()->Init(92,"lo");
    using Message=unitree_go::msg::dds_::HeightMap_;
    const std::string topic="rt/go2/test_camera_height_map";
    utils::PolicyHeightMap receiver(false,.3f);receiver.start(topic,.5);
    unitree::robot::ChannelPublisher<Message> elevation(topic),mask(topic+"_missing_mask");
    elevation.InitChannel();mask.InitChannel();
    Message h,m;
    const auto now=[](){return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();};
    for(auto* v:{&h,&m}) {
        v->stamp(now());v->frame_id("base_yaw_relative");v->resolution(.1f);v->width(17);v->height(11);v->origin({-.5f,-.5f});v->data().assign(187,0);
    }
    h.stamp(now());m.stamp(h.stamp());h.data().assign(187,-.35f);
    h.data()[4*17+2]=3.25f;h.data()[1*17+4]=7.f;m.data()[1*17+4]=1;
    std::vector<float> image;
    bool ready=false;
    for(int i=0;i<100;++i) {
        elevation.Write(h);mask.Write(m);std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if(receiver.sample(image)){ready=true;break;}
    }
    if(!ready||image[2*11+4]!=3.25f||image[4*11+1]!=0||image[187+4*11+1]!=1)
        throw std::runtime_error("Unclipped training frame, paired mask or DDS-to-network layout rejected");
    h.stamp(now());m.stamp(h.stamp());h.data()[4*17+2]=std::numeric_limits<float>::quiet_NaN();
    for(int i=0;i<5;++i){elevation.Write(h);mask.Write(m);std::this_thread::sleep_for(std::chrono::milliseconds(10));}
    if(!receiver.sample(image)||image[2*11+4]!=3.25f)throw std::runtime_error("Nonfinite height replaced valid frame");
    h.stamp(now());m.stamp(h.stamp());h.data()[4*17+2]=4.f;m.data()[0]=.5f;
    for(int i=0;i<5;++i){elevation.Write(h);mask.Write(m);std::this_thread::sleep_for(std::chrono::milliseconds(10));}
    if(!receiver.sample(image)||image[2*11+4]!=3.25f)throw std::runtime_error("Invalid mask replaced valid frame");
    h.stamp(now());m.stamp(h.stamp());h.data().assign(187,0);m.data().assign(187,1);
    bool all_missing=false;
    for(int i=0;i<10;++i) {
        elevation.Write(h);mask.Write(m);std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if(receiver.sample(image)&&std::all_of(image.begin()+187,image.end(),[](float v){return v==1;})){all_missing=true;break;}
    }
    if(!all_missing)throw std::runtime_error("Fresh all-unknown camera frame treated as transport failure");
    std::this_thread::sleep_for(std::chrono::milliseconds(550));
    if(receiver.sample(image))throw std::runtime_error("Stale camera frame accepted");
    std::cout<<"Unclipped camera observations, paired DDS layout and invalid-value rejection passed\n";
}
