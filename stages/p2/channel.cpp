// A separate event-driven multi-sender AP. Packets retain the delay at launch.
#include "ns3/aqua-sim-propagation-simple.h"
#include "ns3/constant-position-mobility-model.h"
#include "ns3/node-container.h"
#include "ns3/packet.h"
#include "ns3/simulator.h"
#include <memory>
using namespace ns3;

namespace {
class SlottedAP {
    NodeContainer nodes;
    Ptr<AquaSimSimplePropagation> prop=CreateObject<AquaSimSimplePropagation>();
    Ptr<MobilityModel> pos[17];
    int d[16]={}, n, learners;
    int arrivals=0, mask=0, ack=0;
    void receive(int i, Ptr<Packet> p) {
        ++arrivals; // two packets from one moving source can arrive together
        mask|=1<<i;
    }
    void resolve() {
        if (arrivals==1)
            for(int i=0;i<learners;++i)
                Simulator::Schedule(Seconds(d[i]),[this,i](){ack|=1<<i;});
    }
public:
    SlottedAP(int n,int agents):n(n),learners(agents) {
        nodes.Create(n+1);
        for(int i=0;i<=n;++i) {
            pos[i]=CreateObject<ConstantPositionMobilityModel>();
            nodes.Get(i)->AggregateObject(pos[i]);
        }
    }
    int step(const int *delays, int tx) {
        arrivals=mask=ack=0;
        for(int i=0;i<n;++i) {
            if(delays[i]<1 || delays[i]>1000) return -1;
            if(d[i]!=delays[i]) {
                pos[i]->SetPosition(Vector(1500.*delays[i],0,0));
                auto up=prop->PDelay(pos[i],pos[n]);
                if(up!=Seconds(delays[i]) || up!=prop->PDelay(pos[n],pos[i])) return -2;
                d[i]=delays[i];
            }
            if(tx&(1<<i))
                Simulator::Schedule(Seconds(d[i])+NanoSeconds(1),&SlottedAP::receive,this,i,Create<Packet>(1));
        }
        // Stop at the next slot boundary. Resolve after every equal-time arrival.
        Simulator::Schedule(NanoSeconds(2),&SlottedAP::resolve,this);
        Simulator::Stop(Seconds(1));
        Simulator::Run();
        return (arrivals<<24)|(ack<<16)|mask;
    }
    int range(int i) const {return d[i];}
};
std::unique_ptr<SlottedAP> channel;
}
extern "C" int open_ap(int n,int k) {
    if(channel || n>16 || k<1 || k>8 || n<k) return -1;
    channel=std::make_unique<SlottedAP>(n,k);
    return 0;
}
extern "C" int step_ap(const int *d,int tx){return channel->step(d,tx);}
extern "C" int beacon(int i){return channel->range(i);}
extern "C" void close_ap(){Simulator::Destroy();channel.reset();}