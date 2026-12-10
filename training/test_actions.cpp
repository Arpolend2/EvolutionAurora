#define main simulatorMain
#include "simulator.cpp"
#undef main

#include <QDataStream>

#include <cmath>

namespace {

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

EvolutionGame::AppliedTrait makeTrait(int id, const QString& name, bool stored = false)
{
    EvolutionGame::AppliedTrait result;
    result.card.id = id;
    result.card.trait = name;
    result.fatStored = stored;
    return result;
}

void checkActions(const EvolutionGame& game, const std::vector<Action>& actions)
{
    require(!actions.empty(), "no actions");
    for (const Action& action : actions) {
        QByteArray snapshot;
        QDataStream out(&snapshot, QIODevice::WriteOnly);
        game.writeState(out);
        EvolutionGame copy(nullptr, false);
        QDataStream in(&snapshot, QIODevice::ReadOnly);
        require(copy.readState(in), "cannot copy game");
        apply(copy, action);
    }
}

bool hasKind(const std::vector<Action>& actions, Kind kind)
{
    return std::any_of(actions.begin(), actions.end(),
                       [kind](const Action& action) { return action.kind == kind; });
}

} // namespace

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    try {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.game_finished_ = true;
        for (int scenario = 0; scenario < 3; ++scenario) {
            if (scenario == 1)
                game.players_[0].score = 3;
            if (scenario == 2) {
                game.players_[1].score = 3;
                game.players_[1].discard.push_back({99, QStringLiteral("Большой"), {}});
            }
            const QJsonArray round = roundWinners(game);
            const QVariantList final = game.players();
            for (int player = 0; player < 2; ++player)
                require(round[player].toBool() == final[player].toMap().value(QStringLiteral("winner")).toBool(),
                        "round and final winner rules differ");
        }
        game.game_finished_ = false;
        game.players_[0].score = 0;
        game.players_[1].score = 0;
        game.players_[1].discard.clear();
        game.phase_ = QStringLiteral("development");
        game.round_ = 2;
        game.players_[0].hand = {
            {1, QStringLiteral("Паразит"), QStringLiteral("Хищник")},
            {2, QStringLiteral("Симбиоз"), QStringLiteral("Жировой запас")}
        };
        game.players_[1].hand = {{3, QStringLiteral("Большой"), {}}};
        EvolutionGame::Animal first;
        first.id = 1;
        EvolutionGame::Animal second;
        second.id = 2;
        EvolutionGame::Animal target;
        target.id = 3;
        game.players_[0].animals = {first, second};
        game.players_[1].animals = {target};

        auto actions = developmentActions(game);
        require(hasKind(actions, Animal) && hasKind(actions, Trait) && hasKind(actions, Pair) &&
                hasKind(actions, DevelopmentPass), "missing development action");
        checkActions(game, actions);
        const int teacher = developmentTeacher(game, actions);
        require(teacher >= 0 && teacher < static_cast<int>(actions.size()), "invalid teacher action");
        const QJsonArray visible = features(game, 0, actions.front());
        game.players_[1].hand[0].trait = QStringLiteral("Хищник");
        game.deck_.push_back({99, QStringLiteral("Паразит"), {}});
        require(features(game, 0, actions.front()) == visible, "hidden information leaked");
        require(developmentTeacher(game, actions) == teacher, "teacher leaked hidden information");
        game.players_[1].animals[0].traits.push_back(makeTrait(50, QStringLiteral("Большой")));
        require(features(game, 0, actions.front()) != visible, "public board summary is missing");
        game.players_[1].animals[0].traits.clear();
        game.players_[0].hand[0].trait = QStringLiteral("Большой");
        require(features(game, 0, actions.front()) != visible, "own played card is invisible");

        EvolutionGame multiplayer(nullptr, false);
        multiplayer.players_.resize(3);
        multiplayer.phase_ = QStringLiteral("development");
        multiplayer.players_[0].hand = {{40, QStringLiteral("Паразит"), {}}};
        for (int player = 1; player < 3; ++player) {
            EvolutionGame::Animal rival;
            rival.id = player + 10;
            rival.card.id = rival.id + 100;
            multiplayer.players_[static_cast<std::size_t>(player)].animals.push_back(rival);
        }
        const auto multiplayerActions = developmentActions(multiplayer);
        require(std::any_of(multiplayerActions.begin(), multiplayerActions.end(),
                            [](const Action& action) {
                                return action.kind == Trait && action.first == 12;
                            }), "parasite cannot target the third player");
        require(features(multiplayer, 0, multiplayerActions.front()).size() == FeatureCount,
                "multiplayer features changed dimensions");
        const QJsonArray multiplayerVisible = features(multiplayer, 0, multiplayerActions.front());
        multiplayer.players_[2].hand.push_back({80, QStringLiteral("Паразит"), {}});
        require(features(multiplayer, 0, multiplayerActions.front()) == multiplayerVisible,
                "multiplayer hidden hand leaked");

        game.phase_ = QStringLiteral("feeding");
        game.food_supply_ = 3;
        game.feeding_turn_ = 1;
        auto& animal = game.players_[0].animals[0];
        animal.traits = {
            makeTrait(10, QStringLiteral("Хищник")),
            makeTrait(11, QStringLiteral("Пиратство")),
            makeTrait(12, QStringLiteral("Жировой запас"), true),
            makeTrait(13, QStringLiteral("Топотун")),
            makeTrait(14, QStringLiteral("Спячка"))
        };
        game.players_[1].animals[0].traits = {makeTrait(15, QStringLiteral("Большой"))};
        game.players_[1].animals[0].food = 1;
        game.players_[1].animals[0].lightFood = 1;
        actions = feedingActions(game);
        require(hasKind(actions, Feed) && hasKind(actions, Attack) && hasKind(actions, Activate) &&
                hasKind(actions, Fat) && hasKind(actions, Steal), "missing feeding action");
        require(!hasKind(actions, FeedingPass), "illegal feeding pass offered");
        checkActions(game, actions);
        game.feeding_action_done_ = true;
        actions = feedingActions(game);
        require(hasKind(actions, FeedingPass) && !hasKind(actions, Feed) &&
                !hasKind(actions, Attack) && !hasKind(actions, Fat), "wrong post-action options");
        checkActions(game, actions);

        game.feeding_action_done_ = false;
        game.defense_attacker_ = 1;
        game.defense_target_ = 3;
        game.defense_original_target_ = 3;
        game.players_[1].animals.push_back(second);
        game.players_[1].animals.back().id = 4;
        game.players_[1].animals[0].traits = {
            makeTrait(20, QStringLiteral("Быстрое")),
            makeTrait(21, QStringLiteral("Мимикрия")),
            makeTrait(22, QStringLiteral("Отбрасывание хвоста"))
        };
        actions = defenseActions(game);
        require(actions.size() == 1 && hasKind(actions, Fast), "fast defense must be first");
        checkActions(game, actions);
        game.defense_fast_used_ = true;
        actions = defenseActions(game);
        require(hasKind(actions, Mimic) && hasKind(actions, Tail) && !hasKind(actions, Accept),
                "missing defense action");
        checkActions(game, actions);
        for (int players = 2; players <= 4; ++players)
            require(std::abs(EvolutionBot::probeScore(players) - EvolutionBot::networkProbeScore(players)) < 1e-4f,
                    "C++ policy does not match the exported PyTorch network");
        for (int players = 2; players <= 4; ++players) {
            for (int match = 0; match < 5; ++match) {
                EvolutionGame bots(nullptr, false);
                require(bots.startGame(players, players - 1), "cannot start a bot game");
                bots.players_[0].bot = true;
                for (int step = 0; step < 2000 && !bots.gameFinished(); ++step) {
                    if (bots.phase() == QStringLiteral("development"))
                        bots.playBotDevelopment();
                    else if (bots.phase() == QStringLiteral("roll"))
                        require(bots.rollFood() && bots.finishFoodRoll(), "bot food roll failed");
                    else if (bots.phase() == QStringLiteral("feeding"))
                        bots.playBotFeeding();
                    else if (bots.phase() == QStringLiteral("result"))
                        bots.nextRound();
                    else if (bots.phase() == QStringLiteral("transfer"))
                        bots.acknowledgeTransfer();
                }
                require(bots.gameFinished(), "trained bots did not finish a game");
            }
        }
        std::cout << "action, hidden-information and trained bot checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "action test: " << error.what() << '\n';
        return 1;
    }
}
