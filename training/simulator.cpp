#include "../EvolutionGame.h"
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
#include <unordered_map>
#include <vector>

using namespace evolution_bot;

class EvolutionSimulator
{
public:
    static void playGame(int baselinePlayer, int playerCount);

private:
    static QJsonObject structuredObservation(const EvolutionGame& game, int player,
                                             std::unordered_map<int, int>& animalIndices,
                                             const QString& decisionPhase);
    static QByteArray snapshot(const EvolutionGame& game);
    static void restore(EvolutionGame& game, const QByteArray& data);
    static QByteArray comparableState(EvolutionGame& game);
    static void validateObservationVisibility(const EvolutionGame& game, int player,
                                              const QJsonObject& observation);
    static int developmentTeacher(const EvolutionGame& game, const std::vector<Action>& actions);
    static int choose(const EvolutionGame& game, int player, const std::vector<Action>& actions,
                      const char* phase);
    static QJsonArray roundWinners(const EvolutionGame& game);
};

namespace {

QJsonArray features(const EvolutionGame& game, int player, const Action& action)
{
    QJsonArray result;
    for (float value : EvolutionBot::features(game, player, action))
        result.append(static_cast<double>(value));
    return result;
}

const std::array<QString, 19> structuredTraits = {{
    QStringLiteral("Водоплавающее"), QStringLiteral("Большой"),
    QStringLiteral("Сотрудничество"), QStringLiteral("Паразит"),
    QStringLiteral("Быстрое"), QStringLiteral("Мимикрия"),
    QStringLiteral("Падальщик"), QStringLiteral("Симбиоз"),
    QStringLiteral("Пиратство"), QStringLiteral("Отбрасывание хвоста"),
    QStringLiteral("Взаимодействие"), QStringLiteral("Топотун"),
    QStringLiteral("Спячка"), QStringLiteral("Ядовитое"),
    QStringLiteral("Норное"), QStringLiteral("Камуфляж"),
    QStringLiteral("Острое зрение"), QStringLiteral("Хищник"),
    QStringLiteral("Жировой запас")
}};

int traitId(const QString& name)
{
    if (name.isEmpty())
        return 0;
    for (std::size_t index = 0; index < structuredTraits.size(); ++index) {
        if (structuredTraits[index] == name)
            return static_cast<int>(index) + 1;
    }
    return 20;
}

} // namespace

QJsonObject EvolutionSimulator::structuredObservation(const EvolutionGame& game, int player,
                                                      std::unordered_map<int, int>& animalIndices,
                                                      const QString& decisionPhase)
{
    QJsonObject observation;
    QJsonArray global;
    global.append(game.round_ / 10.0);
    global.append(game.food_supply_ / 10.0);
    global.append(game.final_round_);
    global.append(game.feeding_action_done_);
    global.append(game.active_player_ == player);
    global.append(game.first_player_ == player);
    global.append(game.feeding_turn_ / 20.0);
    observation.insert(QStringLiteral("global"), global);
    observation.insert(QStringLiteral("phase"), decisionPhase);

    std::vector<int> playerOrder;
    playerOrder.reserve(static_cast<std::size_t>(game.playerCount()));
    for (int offset = 0; offset < game.playerCount(); ++offset)
        playerOrder.push_back((player + offset) % game.playerCount());

    QJsonArray players;
    for (const int actualPlayer : playerOrder) {
        const auto& state = game.players_[static_cast<std::size_t>(actualPlayer)];
        QJsonObject encoded;
        QJsonArray values;
        values.append(state.score / 30.0);
        values.append(static_cast<double>(state.hand.size()) / 10.0);
        values.append(static_cast<double>(state.animals.size()) / 10.0);
        values.append(static_cast<double>(state.discard.size()) / 42.0);
        values.append(state.passedDevelopment);
        encoded.insert(QStringLiteral("features"), values);
        players.append(encoded);
    }
    observation.insert(QStringLiteral("players"), players);

    QJsonArray hand;
    for (const auto& card : game.players_[static_cast<std::size_t>(player)].hand) {
        QJsonArray traits;
        traits.append(traitId(card.trait));
        traits.append(traitId(card.secondaryTrait));
        hand.append(traits);
    }
    observation.insert(QStringLiteral("hand"), hand);

    int totalAnimals = 0;
    for (const int actualPlayer : playerOrder)
        totalAnimals += static_cast<int>(game.players_[static_cast<std::size_t>(actualPlayer)].animals.size());
    animalIndices.clear();
    animalIndices.reserve(static_cast<std::size_t>(totalAnimals));

    QJsonArray animals;
    int animalIndex = 0;
    for (std::size_t ownerIndex = 0; ownerIndex < playerOrder.size(); ++ownerIndex) {
        const auto& board = game.players_[static_cast<std::size_t>(playerOrder[ownerIndex])].animals;
        for (const auto& animal : board) {
            animalIndices.emplace(animal.id, animalIndex++);
            int stored = 0;
            bool pirateUsed = false;
            bool stompUsed = false;
            bool sleptLastRound = false;
            QJsonArray appliedTraits;
            for (const auto& applied : animal.traits) {
                const int id = traitId(applied.name());
                if (id > 0)
                    appliedTraits.append(id);
                stored += applied.name() == QStringLiteral("Жировой запас") && applied.fatStored;
                pirateUsed = pirateUsed ||
                    (applied.name() == QStringLiteral("Пиратство") && applied.lastUsedRound == game.round_);
                stompUsed = stompUsed ||
                    (applied.name() == QStringLiteral("Топотун") && applied.lastUsedTurn == game.feeding_turn_);
                sleptLastRound = sleptLastRound ||
                    (applied.name() == QStringLiteral("Спячка") && applied.lastUsedRound == game.round_ - 1);
            }

            QJsonObject encoded;
            encoded.insert(QStringLiteral("owner"), static_cast<int>(ownerIndex));
            QJsonArray values;
            values.append(animal.food / 5.0);
            values.append(game.animalNeed(animal) / 5.0);
            values.append(animal.lightFood / 5.0);
            values.append(animal.sleeping);
            values.append(animal.poisoned);
            values.append(animal.predatorUsed);
            values.append(static_cast<double>(animal.traits.size()) / 10.0);
            values.append(stored / 5.0);
            values.append(pirateUsed);
            values.append(stompUsed);
            values.append(sleptLastRound);
            values.append(game.isFed(animal));
            encoded.insert(QStringLiteral("features"), values);
            encoded.insert(QStringLiteral("traits"), appliedTraits);
            animals.append(encoded);
        }
    }
    observation.insert(QStringLiteral("animals"), animals);

    QJsonArray pairs;
    for (const auto& pair : game.pairs_) {
        const auto first = animalIndices.find(pair.firstId);
        const auto second = animalIndices.find(pair.secondId);
        if (first == animalIndices.end() || second == animalIndices.end())
            continue;
        QJsonArray edge;
        edge.append(first->second);
        edge.append(second->second);
        edge.append(traitId(pair.name()));
        pairs.append(edge);
    }
    observation.insert(QStringLiteral("pairs"), pairs);
    return observation;
}

namespace {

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

} // namespace

QByteArray EvolutionSimulator::snapshot(const EvolutionGame& game)
{
    QByteArray data;
    QDataStream out(&data, QIODevice::WriteOnly);
    game.writeState(out);
    return data;
}

void EvolutionSimulator::restore(EvolutionGame& game, const QByteArray& data)
{
    QDataStream in(data);
    if (!game.readState(in))
        throw std::runtime_error("could not copy game state");
}

QByteArray EvolutionSimulator::comparableState(EvolutionGame& game)
{
    game.status_.clear();
    game.testLog_.clear();
    return snapshot(game);
}

void EvolutionSimulator::validateObservationVisibility(const EvolutionGame& game, int player,
                                                       const QJsonObject& observation)
{
    EvolutionGame changed(nullptr, false);
    restore(changed, snapshot(game));
    const int opponent = (player + 1) % changed.playerCount();
    auto& hiddenHand = changed.players_[static_cast<std::size_t>(opponent)].hand;
    if (!hiddenHand.empty()) {
        const QString original = hiddenHand.front().trait;
        hiddenHand.front().trait = original == structuredTraits.front()
            ? structuredTraits.back() : structuredTraits.front();
    }
    std::reverse(changed.deck_.begin(), changed.deck_.end());
    std::unordered_map<int, int> changedAnimalIndices;
    if (structuredObservation(changed, player, changedAnimalIndices,
                              observation.value(QStringLiteral("phase")).toString()) != observation)
        throw std::runtime_error("structured observation reveals hidden hand or deck data");
}

int EvolutionSimulator::developmentTeacher(const EvolutionGame& game, const std::vector<Action>& actions)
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

int EvolutionSimulator::choose(const EvolutionGame& game, int player,
                               const std::vector<Action>& actions, const char* phase)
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
    std::unordered_map<int, int> animalIndices;
    const QJsonObject observation = structuredObservation(
        game, player, animalIndices, QString::fromLatin1(phase));
    if (std::getenv("EVOLUTION_TEST_INFORMATION"))
        validateObservationVisibility(game, player, observation);
    const auto& hand = game.players_[static_cast<std::size_t>(player)].hand;
    QJsonArray options;
    for (const Action& candidate : actions) {
        QJsonObject option;
        option.insert(QStringLiteral("kind"), QString::fromLatin1(EvolutionBot::kindName(candidate.kind)));
        option.insert(QStringLiteral("features"), features(game, player, candidate));
        const bool cardAction = candidate.kind == Animal || candidate.kind == Trait || candidate.kind == Pair;
        const bool validCard = cardAction && candidate.card >= 0 &&
            candidate.card < static_cast<int>(hand.size());
        const auto first = animalIndices.find(candidate.first);
        const auto second = animalIndices.find(candidate.second);
        option.insert(QStringLiteral("kind_id"), static_cast<int>(candidate.kind));
        option.insert(QStringLiteral("trait_id"), traitId(candidate.trait));
        option.insert(QStringLiteral("card_index"), validCard ? candidate.card : -1);
        option.insert(QStringLiteral("amount"), candidate.amount / 5.0);
        option.insert(QStringLiteral("property"), candidate.property);
        option.insert(QStringLiteral("first_animal"),
                      first == animalIndices.end() ? -1 : first->second);
        option.insert(QStringLiteral("second_animal"),
                      second == animalIndices.end() ? -1 : second->second);
        options.append(option);
    }
    QJsonObject message;
    message.insert(QStringLiteral("type"), QStringLiteral("decision"));
    message.insert(QStringLiteral("phase"), QString::fromLatin1(phase));
    message.insert(QStringLiteral("player"), player);
    message.insert(QStringLiteral("observation"), observation);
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

QJsonArray EvolutionSimulator::roundWinners(const EvolutionGame& game)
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

void EvolutionSimulator::playGame(int baselinePlayer, int playerCount)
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
            EvolutionSimulator::playGame(playerIndex, playerCount);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "simulator: " << error.what() << '\n';
        return 1;
    }
}
