#include <QObject>
#include <QStringList>
#include <QVariantList>
#include <vector>

#define private public
#include "../EvolutionGame.h"
#undef private
#include "../EvolutionBot.h"

#include <QCoreApplication>
#include <QDataStream>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace evolution_bot;

QJsonArray features(const EvolutionGame& game, int player, const Action& action)
{
    QJsonArray result;
    for (float value : EvolutionBot::features(game, player, action))
        result.append(static_cast<double>(value));
    return result;
}

std::vector<Action> developmentActions(const EvolutionGame& game)
{
    return EvolutionBot::developmentActions(game);
}

std::vector<Action> feedingActions(const EvolutionGame& game)
{
    return EvolutionBot::feedingActions(game);
}

std::vector<Action> defenseActions(const EvolutionGame& game)
{
    return EvolutionBot::defenseActions(game);
}

void output(const QJsonObject& value)
{
    std::cout << QJsonDocument(value).toJson(QJsonDocument::Compact).constData() << std::endl;
}

void apply(EvolutionGame& game, const Action& a);

QByteArray snapshot(const EvolutionGame& game)
{
    QByteArray data;
    QDataStream out(&data, QIODevice::WriteOnly);
    game.writeState(out);
    return data;
}

void restore(EvolutionGame& game, const QByteArray& data)
{
    QDataStream in(data);
    if (!game.readState(in))
        throw std::runtime_error("could not copy game state");
}

QByteArray comparableState(EvolutionGame& game)
{
    game.status_.clear();
    game.testLog_.clear();
    return snapshot(game);
}

int developmentTeacher(const EvolutionGame& game, const std::vector<Action>& actions)
{
    const QByteArray original = snapshot(game);
    EvolutionGame teacher(nullptr, false);
    restore(teacher, original);
    teacher.playHeuristicDevelopment();
    const QByteArray expected = comparableState(teacher);
    for (std::size_t index = 0; index < actions.size(); ++index) {
        EvolutionGame candidate(nullptr, false);
        restore(candidate, original);
        apply(candidate, actions[index]);
        if (comparableState(candidate) == expected)
            return static_cast<int>(index);
    }
    throw std::runtime_error("baseline development move is not among legal actions");
}

int choose(const EvolutionGame& game, int player, const std::vector<Action>& actions, const char* phase)
{
    if (actions.empty())
        throw std::runtime_error("no legal actions in a decision state");
    if (std::getenv("EVOLUTION_VALIDATE_ACTIONS")) {
        QByteArray snapshot;
        QDataStream out(&snapshot, QIODevice::WriteOnly);
        game.writeState(out);
        for (const Action& candidate : actions) {
            EvolutionGame copy(nullptr, false);
            QDataStream in(&snapshot, QIODevice::ReadOnly);
            if (!copy.readState(in))
                throw std::runtime_error("could not copy game for action validation");
            apply(copy, candidate);
        }
    }
    QJsonArray options;
    for (const Action& candidate : actions) {
        QJsonObject option;
        option.insert(QStringLiteral("kind"), QString::fromLatin1(EvolutionBot::kindName(candidate.kind)));
        option.insert(QStringLiteral("features"), features(game, player, candidate));
        options.append(option);
    }
    QJsonObject message;
    message.insert(QStringLiteral("type"), QStringLiteral("decision"));
    message.insert(QStringLiteral("phase"), QString::fromLatin1(phase));
    message.insert(QStringLiteral("player"), player);
    message.insert(QStringLiteral("actions"), options);
    if (std::getenv("EVOLUTION_DEVELOPMENT_TEACHER") && std::string(phase) == "development")
        message.insert(QStringLiteral("teacher"), developmentTeacher(game, actions));
    output(message);
    std::string line;
    if (!std::getline(std::cin, line))
        throw std::runtime_error("input closed while waiting for an action");
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
    std::size_t parsed = 0;
    const int selected = std::stoi(line, &parsed);
    if (parsed != line.size() || selected < 0 || selected >= static_cast<int>(actions.size()))
        throw std::runtime_error("invalid action index");
    return selected;
}

void apply(EvolutionGame& game, const Action& a)
{
    if (!EvolutionBot::apply(game, a))
        throw std::runtime_error("selected action rejected by game engine");
}

void defendBaseline(EvolutionGame& game)
{
    const auto options = defenseActions(game);
    apply(game, options.front());
}

QJsonArray roundWinners(const EvolutionGame& game)
{
    QJsonArray winners;
    for (const auto& player : game.players_) {
        bool winner = true;
        for (const auto& other : game.players_) {
            if (other.score > player.score ||
                (other.score == player.score && other.discard.size() > player.discard.size()))
                winner = false;
        }
        winners.append(winner);
    }
    return winners;
}

void playGame(int baselinePlayer, int playerCount)
{
    EvolutionGame game(nullptr, false);
    game.heuristic_bots_ = true;
    if (!game.startGame(playerCount, 0))
        throw std::runtime_error("could not start a game");
    for (int player = 0; player < game.playerCount(); ++player)
        game.players_[static_cast<std::size_t>(player)].bot =
            playerCount > 2 ? player != baselinePlayer : player == baselinePlayer;
    int steps = 0;
    while (!game.gameFinished()) {
        if (++steps > 20000)
            throw std::runtime_error("game did not finish in 20000 steps");
        const QString previousPhase = game.phase();
        if (game.phase() == QStringLiteral("transfer")) {
            game.acknowledgeTransfer();
        } else if (!game.defense().isEmpty()) {
            int owner = -1;
            game.findAnimal(game.defense_target_, &owner);
            if (game.players_[static_cast<std::size_t>(owner)].bot)
                defendBaseline(game);
            else {
                const auto actions = defenseActions(game);
                apply(game, actions[static_cast<std::size_t>(choose(game, owner, actions, "defense"))]);
            }
        } else if (game.phase() == QStringLiteral("development")) {
            const int player = game.activePlayer();
            if (game.players_[static_cast<std::size_t>(player)].bot)
                game.playBotDevelopment();
            else {
                const auto actions = developmentActions(game);
                apply(game, actions[static_cast<std::size_t>(choose(game, player, actions, "development"))]);
            }
        } else if (game.phase() == QStringLiteral("roll")) {
            if (!game.rollFood() || !game.finishFoodRoll())
                throw std::runtime_error("food roll failed");
        } else if (game.phase() == QStringLiteral("feeding")) {
            const int player = game.activePlayer();
            if (game.players_[static_cast<std::size_t>(player)].bot)
                game.playBotFeeding();
            else {
                const auto actions = feedingActions(game);
                apply(game, actions[static_cast<std::size_t>(choose(game, player, actions, "feeding"))]);
            }
        } else if (game.phase() == QStringLiteral("result")) {
            game.nextRound();
        } else {
            throw std::runtime_error("unexpected game phase");
        }
        if (std::getenv("EVOLUTION_ROUND_RESULTS") &&
            previousPhase != QStringLiteral("result") && game.phase() == QStringLiteral("result")) {
            QJsonArray scores;
            for (const auto& player : game.players_)
                scores.append(player.score);
            QJsonObject event;
            event.insert(QStringLiteral("type"), QStringLiteral("round_result"));
            event.insert(QStringLiteral("round"), game.round_);
            event.insert(QStringLiteral("scores"), scores);
            event.insert(QStringLiteral("winners"), roundWinners(game));
            output(event);
        }
    }
    QJsonArray winners;
    for (const QVariant& player : game.players())
        winners.append(player.toMap().value(QStringLiteral("winner")).toBool());
    QJsonObject result;
    result.insert(QStringLiteral("type"), QStringLiteral("result"));
    result.insert(QStringLiteral("winners"), winners);
    result.insert(QStringLiteral("steps"), steps);
    output(result);
}

} // namespace

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    try {
        if (argc != 3 && argc != 4)
            throw std::runtime_error("usage: simulator baseline-or-policy-seat games [player-count]");
        const std::string argument(argv[1]);
        std::size_t parsed = 0;
        const int games = std::stoi(argv[2], &parsed);
        if (parsed != std::string(argv[2]).size() || games < 1)
            throw std::runtime_error("games must be a positive integer");
        int playerCount = 2;
        if (argc == 4) {
            const std::string playerArgument(argv[3]);
            playerCount = std::stoi(playerArgument, &parsed);
            if (parsed != playerArgument.size() || playerCount < 2 || playerCount > 4)
                throw std::runtime_error("player count must be between 2 and 4");
        }
        const int playerIndex = std::stoi(argument, &parsed);
        if (parsed != argument.size())
            throw std::runtime_error("invalid baseline or policy seat");
        if ((playerCount == 2 && argument != "-1" && argument != "0" && argument != "1") ||
            (playerCount > 2 && (playerIndex < 0 || playerIndex >= playerCount)))
            throw std::runtime_error(playerCount == 2
                ? "baseline player must be -1, 0 or 1"
                : "policy seat must be between 0 and player-count minus one");
        for (int i = 0; i < games; ++i)
            playGame(playerIndex, playerCount);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "simulator: " << error.what() << '\n';
        return 1;
    }
}
