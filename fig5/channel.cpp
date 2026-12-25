// Fig. 5 slotted AP. One simulated second represents one time slot.
#include "ns3/aqua-sim-propagation-simple.h"
#include "ns3/constant-position-mobility-model.h"
#include "ns3/node-container.h"
#include "ns3/packet.h"
#include "ns3/simulator.h"
#include <memory>
using namespace ns3;

namespace {
class Fig5Channel {
    NodeContainer nodes;
    Time up, down, tdmaDelay, alohaDelay;
    int used, slot=0, feedback=-1;
    bool mixed, onlyAloha;
    int64_t lastArrival=-1;
    int sources=0;

    Ptr<MobilityModel> place(int i, double x) {
        auto m=CreateObject<ConstantPositionMobilityModel>();
        m->SetPosition(Vector(x,0,0));
        nodes.Get(i)->AggregateObject(m);
        return m;
    }

    void arrive(int bit, Ptr<Packet> packet) {
        auto now=Simulator::Now().GetTimeStep();
        if (lastArrival!=now) {
            lastArrival=now;
            sources=0;
        }
        if (packet) sources |= bit;
    }

    void traffic(int s, bool aloha) {
        if (!onlyAloha && (s+10)%10 >= 10-used)
            Simulator::Schedule(tdmaDelay, &Fig5Channel::arrive,this,2,Create<Packet>(1));
        if ((onlyAloha || mixed) && aloha)
            Simulator::Schedule(alohaDelay, &Fig5Channel::arrive,this,4,Create<Packet>(1));
    }

    void decide(Ptr<Packet> agent) {
        // Other propagation delays exceed 5. Their coincident arrivals are queued first.
        arrive(1,agent);
        int mask=sources;
        Simulator::Schedule(down,[this,mask](){feedback=mask;});
    }
public:
    Fig5Channel(int scenario,int x,const unsigned char *pre) :
        used(x),mixed(scenario==2),onlyAloha(scenario==1) {
        nodes.Create(mixed ? 4 : 3);
        auto ap=place(0,0), dr=place(1,7500), other=place(2,-12000);
        auto prop=CreateObject<AquaSimSimplePropagation>();
        up=prop->PDelay(dr,ap);
        down=prop->PDelay(ap,dr);
        tdmaDelay=prop->PDelay(other,ap);
        alohaDelay=mixed ? prop->PDelay(place(3,9000),ap) : tdmaDelay;
        for (int i=-8;i<0;++i)
            Simulator::Schedule(Seconds(i+8),&Fig5Channel::traffic,this,i,bool(pre[i+8]));
        Simulator::Stop(Seconds(8));
        Simulator::Run();
    }
    bool valid() const {
        return up==Seconds(5) && down==Seconds(5) && tdmaDelay==Seconds(8)
               && alohaDelay==Seconds(mixed?6:8);
    }
    int step(int action,int aloha) {
        feedback=-1;
        traffic(slot++,aloha);
        Ptr<Packet> packet=action ? Create<Packet>(1) : nullptr;
        Simulator::Schedule(up,&Fig5Channel::decide,this,packet);
        Simulator::Stop(Seconds(1));
        Simulator::Run();
        return feedback;
    }
};
std::unique_ptr<Fig5Channel> sim;
}
extern "C" int fig_start(int scenario,int x,const unsigned char* pre) {
    if (sim || x<0 || x>10 || scenario<0 || scenario>2) return -1;
    sim=std::make_unique<Fig5Channel>(scenario,x,pre);
    return sim->valid()?0:-2;
}
extern "C" int fig_step(int a,int b) {return sim->step(a,b);}
extern "C" void fig_close() {Simulator::Destroy();sim.reset();}