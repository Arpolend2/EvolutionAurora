#pragma once

#include <QString>

#include <vector>

class EvolutionGame;

namespace evolution_bot {

enum Kind {
    Animal, Trait, Pair, DevelopmentPass, Feed, Attack, Activate,
    Fat, Steal, FeedingPass, Fast, Mimic, Tail, Accept, KindCount
};

struct Action {
    Kind kind;
    int card = -1;
    int first = -1;
    int second = -1;
    int property = 0;
    int amount = 0;
    QString trait;
};

constexpr int FeatureCount = 237;

} // namespace evolution_bot

// Trained policy (training/train.py) and the legal-action encoding shared with the simulator.
class EvolutionBot
{
public:
    using Action = evolution_bot::Action;

    static const char* kindName(evolution_bot::Kind kind);
    static std::vector<Action> developmentActions(const EvolutionGame& game);
    static std::vector<Action> feedingActions(const EvolutionGame& game);
    static std::vector<Action> defenseActions(const EvolutionGame& game);
    static std::vector<float> features(const EvolutionGame& game, int player, const Action& action);
    static float score(int playerCount, const std::vector<float>& features);
    static float probeScore(int playerCount);
    static float networkProbeScore(int playerCount);
    static std::vector<float> graphScores(const EvolutionGame& game, int player,
                                          const std::vector<Action>& actions);
    // Index of the best action for the player, or -1 when there is nothing to choose.
    static int choose(const EvolutionGame& game, int player, const std::vector<Action>& actions);
    static bool apply(EvolutionGame& game, const Action& action);
};
