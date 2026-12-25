// Slotted collision model of DR-DLMA. One simulated second represents one slot.
#include "ns3/aqua-sim-propagation-simple.h"
#include "ns3/constant-position-mobility-model.h"
#include "ns3/node-container.h"
#include "ns3/packet.h"
#include "ns3/simulator.h"
#include <memory>

using namespace ns3;

namespace {
class SlotChannel
{
  public:
    explicit SlotChannel(int used) : m_used(used)
    {
        m_nodes.Create(3); // DR-DLMA, TDMA, AP
        auto agent = Place(0, 7500);
        auto tdma = Place(1, -12000);
        auto ap = Place(2, 0);
        auto propagation = CreateObject<AquaSimSimplePropagation>();
        m_up = propagation->PDelay(agent, ap);
        m_other = propagation->PDelay(tdma, ap);
        m_down = propagation->PDelay(ap, agent);

        // Start the periodic sender early, including transmissions in flight at t=0.
        for (int i = -8; i < 0; ++i)
        {
            Simulator::Schedule(Seconds(i + 8), &SlotChannel::SendTdma, this, i);
        }
        Simulator::Stop(Seconds(8));
        Simulator::Run();
    }

    int Step(int send)
    {
        m_feedback = 0;
        SendTdma(m_slot++);
        Ptr<Packet> packet = send ? Create<Packet>(1) : nullptr;
        Simulator::Schedule(m_up, &SlotChannel::AtAp, this, packet);
        // At equal timestamps, an already scheduled ACK precedes this stop event.
        Simulator::Stop(Seconds(1));
        Simulator::Run();
        return m_feedback;
    }

    bool Valid() const
    {
        return m_up == Seconds(5) && m_other == Seconds(8) && m_down == Seconds(5);
    }

  private:
    Ptr<MobilityModel> Place(int index, double x)
    {
        auto model = CreateObject<ConstantPositionMobilityModel>();
        model->SetPosition(Vector(x, 0, 0));
        m_nodes.Get(index)->AggregateObject(model);
        return model;
    }

    void SendTdma(int slot)
    {
        // Occupy the last X slots of each frame. X=9 matches the authors' env.py.
        if ((slot + 10) % 10 >= 10 - m_used)
        {
            auto packet = Create<Packet>(1);
            Simulator::Schedule(m_other, [this, packet]() {
                m_lastTdma = Simulator::Now();
                m_tdmaPacket = packet;
            });
        }
    }

    void AtAp(Ptr<Packet> agent)
    {
        // TDMA has the longer path, so its same-time arrival was queued first.
        bool other = m_tdmaPacket && m_lastTdma == Simulator::Now();
        int observation = agent ? (other ? -1 : 1) : (other ? 2 : -2);
        Simulator::Schedule(m_down, [this, observation]() { m_feedback = observation; });
    }

    NodeContainer m_nodes;
    Time m_up, m_other, m_down, m_lastTdma;
    Ptr<Packet> m_tdmaPacket;
    int m_used, m_slot = 0, m_feedback = 0;
};

std::unique_ptr<SlotChannel> channel;
} // namespace

extern "C" int dr_start(int used)
{
    if (channel || used < 0 || used > 10)
        return -1;
    channel = std::make_unique<SlotChannel>(used);
    return channel->Valid() ? 0 : -2;
}

extern "C" int dr_step(int action)
{
    return channel->Step(action);
}

extern "C" void dr_close()
{
    Simulator::Destroy();
    channel.reset();
}
