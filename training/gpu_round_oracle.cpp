#include "../EvolutionGame.h"
#include "../EvolutionBot.h"

#include <QCoreApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <string>
#include <vector>

class EvolutionSimulator
{
public:
    static void generate(int count, bool full = false);
    static void generateTurns(int count);
    static void generateDeal(int count);
    static void generateDevelopment(int count);
    static QJsonObject developmentState(const EvolutionGame& game);
    static void generateCatalog();
    static void generateNextRounds(int count);
    static QJsonObject nextRoundState(const EvolutionGame& game);
    static void generateFood(int count);
    static void generatePairOptions(int count);
    static void generateActivate(int count);
    static void generatePiracy(int count);
    static void generateFeedingStart(int count);
    static void generateSimpleMatches(int count);
    static void generatePairMatches(int count, const QString& pairTrait);
    static void generatePiracyMatches(int count);
    static void generateMimicMatches(int count);
    static void generateMultiRoundMatches(int count);
    static void generateCombatMatches(int count, bool humanDefender, bool poisonous = false,
                                      bool tail = false);
    static void verifyHumanAdvance();
};

void EvolutionSimulator::verifyHumanAdvance()
{
    EvolutionGame game(nullptr, false);
    game.players_.resize(2);
    EvolutionGame::Animal predator;
    predator.id = 1;
    predator.card.id = 1;
    predator.food = 1;
    EvolutionGame::AppliedTrait trait;
    trait.card = {3, QStringLiteral("Хищник"), {}};
    predator.traits.push_back(trait);
    game.players_[0].animals.push_back(predator);
    EvolutionGame::Animal fed;
    fed.id = 2;
    fed.card.id = 2;
    fed.food = 1;
    game.players_[1].animals.push_back(fed);
    game.phase_ = QStringLiteral("feeding");
    game.active_player_ = 0;
    game.feeding_turn_ = 10;
    game.food_supply_ = 2;
    game.feeding_action_done_ = true;
    game.feeding_turn_changed_ = true;
    game.passFeeding();
    QJsonObject result;
    result.insert(QStringLiteral("phase"), game.phase_);
    result.insert(QStringLiteral("active"), game.active_player_);
    result.insert(QStringLiteral("turn"), game.feeding_turn_);
    result.insert(QStringLiteral("passes"), game.consecutive_passes_);
    result.insert(QStringLiteral("finished"), game.game_finished_);
    result.insert(QStringLiteral("predatorAlive"), !game.players_[0].animals.empty());
    std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
}

void EvolutionSimulator::generateCombatMatches(int count, bool humanDefender, bool poisonous, bool tail)
{
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.players_[0].hand.push_back({1, QStringLiteral("Водоплавающее"), {}});
        game.players_[0].hand.push_back({3, QStringLiteral("Хищник"), {}});
        game.players_[1].hand.push_back({2, QStringLiteral("Водоплавающее"), {}});
        game.players_[1].hand.push_back({4, poisonous ? QStringLiteral("Ядовитое")
                                                      : tail ? QStringLiteral("Отбрасывание хвоста")
                                                             : QStringLiteral("Быстрое"), {}});
        game.first_player_ = 0;
        game.active_player_ = 0;
        game.round_ = 1;
        game.final_round_ = true;
        game.next_animal_id_ = 1;
        game.phase_ = QStringLiteral("development");
        int roll = 0;
        bool attacked = false, defended = false, escaped = false;
        QJsonArray trace;
        for (int step = 0; step < 100 && !game.game_finished_; ++step) {
            QJsonObject event;
            event.insert(QStringLiteral("phase"), game.phase_);
            event.insert(QStringLiteral("active"), game.active_player_);
            event.insert(QStringLiteral("done"), game.feeding_action_done_);
            event.insert(QStringLiteral("changed"), game.feeding_turn_changed_);
            event.insert(QStringLiteral("passes"), game.consecutive_passes_);
            event.insert(QStringLiteral("supply"), game.food_supply_);
            QJsonArray foods;
            for (const auto& player : game.players_)
                foods.append(player.animals.empty() ? -1 : player.animals[0].food);
            event.insert(QStringLiteral("food"), foods);
            trace.append(event);
            if (game.phase_ == QStringLiteral("transfer")) {
                game.acknowledgeTransfer();
            } else if (game.phase_ == QStringLiteral("development")) {
                const int player = game.active_player_;
                if (game.players_[static_cast<std::size_t>(player)].animals.empty())
                    game.playAnimal(0);
                else
                    game.playTrait(0, game.players_[static_cast<std::size_t>(player)].animals[0].id, 0);
            } else if (game.phase_ == QStringLiteral("roll")) {
                if (!game.rollFood())
                    throw std::runtime_error("combat match roll rejected");
                roll = game.food_supply_ - 2;
                game.players_[1].bot = !humanDefender;
                game.heuristic_bots_ = !humanDefender;
                if (!game.finishFoodRoll())
                    throw std::runtime_error("combat match roll completion rejected");
            } else if (!game.defense().isEmpty()) {
                if (!game.resolveDefense(tail ? QStringLiteral("tail") : QStringLiteral("fast"),
                                         tail ? 4 : -1))
                    throw std::runtime_error("combat match defense rejected");
                defended = true;
                escaped = !game.players_[1].animals.empty();
            } else if (game.phase_ == QStringLiteral("feeding")) {
                if (!attacked) {
                    if (!game.attackAnimal(game.players_[0].animals[0].id,
                                           game.players_[1].animals[0].id))
                        throw std::runtime_error("combat match attack rejected");
                    attacked = true;
                    if (!humanDefender || poisonous) {
                        defended = true;
                        escaped = !game.players_[1].animals.empty();
                    }
                } else {
                    const auto actions = EvolutionBot::feedingActions(game);
                    const auto it = std::find_if(actions.begin(), actions.end(), [](const auto& action) {
                        return action.kind == evolution_bot::Feed;
                    });
                    if (it != actions.end()) {
                        if (!EvolutionBot::apply(game, *it))
                            throw std::runtime_error("combat match feeding rejected");
                    } else {
                        game.passFeeding();
                    }
                }
            } else {
                throw std::runtime_error("unexpected combat match phase");
            }
        }
        if (!game.game_finished_ || !defended)
            throw std::runtime_error("combat match did not finish");
        QJsonArray scores, cards, discards;
        for (const auto& player : game.players_) {
            scores.append(player.score);
            QJsonArray playerCards, playerDiscard;
            for (const auto& animal : player.animals)
                playerCards.append(animal.card.id);
            for (const auto& card : player.discard)
                playerDiscard.append(card.id);
            cards.append(playerCards);
            discards.append(playerDiscard);
        }
        QJsonObject result;
        result.insert(QStringLiteral("die"), roll);
        result.insert(QStringLiteral("escaped"), escaped);
        result.insert(QStringLiteral("scores"), scores);
        result.insert(QStringLiteral("cards"), cards);
        result.insert(QStringLiteral("discards"), discards);
        result.insert(QStringLiteral("turn"), game.feeding_turn_);
        result.insert(QStringLiteral("trace"), trace);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateMultiRoundMatches(int count)
{
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.players_[0].hand = {{1, QStringLiteral("Водоплавающее"), {}}};
        game.players_[1].hand = {{2, QStringLiteral("Водоплавающее"), {}}};
        game.deck_ = {{3, QStringLiteral("Водоплавающее"), {}},
                      {4, QStringLiteral("Водоплавающее"), {}}};
        game.first_player_ = 0;
        game.active_player_ = 0;
        game.round_ = 1;
        game.final_round_ = false;
        game.next_animal_id_ = 1;
        game.phase_ = QStringLiteral("development");
        QJsonArray rolls, firstScores, firstHands;
        for (int step = 0; step < 100 && !game.game_finished_; ++step) {
            if (game.phase_ == QStringLiteral("transfer")) {
                game.acknowledgeTransfer();
            } else if (game.phase_ == QStringLiteral("development")) {
                game.playAnimal(0);
            } else if (game.phase_ == QStringLiteral("roll")) {
                if (!game.rollFood())
                    throw std::runtime_error("multi-round match roll rejected");
                rolls.append(game.food_supply_ - 2);
                if (!game.finishFoodRoll())
                    throw std::runtime_error("multi-round match roll completion rejected");
            } else if (game.phase_ == QStringLiteral("feeding")) {
                const auto actions = EvolutionBot::feedingActions(game);
                const auto it = std::find_if(actions.begin(), actions.end(), [](const auto& action) {
                    return action.kind == evolution_bot::Feed;
                });
                if (it != actions.end()) {
                    if (!EvolutionBot::apply(game, *it))
                        throw std::runtime_error("multi-round feeding rejected");
                } else {
                    game.passFeeding();
                }
            } else if (game.phase_ == QStringLiteral("result")) {
                for (const auto& player : game.players_) {
                    firstScores.append(player.score);
                    QJsonArray hand;
                    for (const auto& card : player.hand)
                        hand.append(card.id);
                    firstHands.append(hand);
                }
                game.nextRound();
            } else {
                throw std::runtime_error("unexpected multi-round match phase");
            }
        }
        if (!game.game_finished_ || rolls.size() != 2 || firstScores.size() != 2)
            throw std::runtime_error("multi-round match did not finish");
        QJsonArray scores, cards, discards;
        for (const auto& player : game.players_) {
            scores.append(player.score);
            QJsonArray playerCards, playerDiscard;
            for (const auto& animal : player.animals)
                playerCards.append(animal.card.id);
            for (const auto& card : player.discard)
                playerDiscard.append(card.id);
            cards.append(playerCards);
            discards.append(playerDiscard);
        }
        QJsonObject result;
        result.insert(QStringLiteral("rolls"), rolls);
        result.insert(QStringLiteral("firstScores"), firstScores);
        result.insert(QStringLiteral("firstHands"), firstHands);
        result.insert(QStringLiteral("scores"), scores);
        result.insert(QStringLiteral("cards"), cards);
        result.insert(QStringLiteral("discards"), discards);
        result.insert(QStringLiteral("turn"), game.feeding_turn_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateMimicMatches(int count)
{
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.players_[0].hand = {{1, QStringLiteral("Водоплавающее"), {}},
                                 {3, QStringLiteral("Хищник"), {}}};
        game.players_[1].hand = {{2, QStringLiteral("Водоплавающее"), {}},
                                 {5, QStringLiteral("Водоплавающее"), {}},
                                 {4, QStringLiteral("Мимикрия"), {}}};
        game.first_player_ = 0;
        game.active_player_ = 0;
        game.round_ = 1;
        game.final_round_ = true;
        game.next_animal_id_ = 1;
        game.phase_ = QStringLiteral("development");
        int roll = 0;
        bool attacked = false, redirected = false;
        for (int step = 0; step < 100 && !game.game_finished_; ++step) {
            if (game.phase_ == QStringLiteral("transfer")) {
                game.acknowledgeTransfer();
            } else if (game.phase_ == QStringLiteral("development")) {
                const int player = game.active_player_;
                auto& animals = game.players_[static_cast<std::size_t>(player)].animals;
                if (animals.empty() || (player == 1 && animals.size() == 1))
                    game.playAnimal(0);
                else
                    game.playTrait(0, animals[0].id, 0);
            } else if (game.phase_ == QStringLiteral("roll")) {
                if (!game.rollFood())
                    throw std::runtime_error("mimic match roll rejected");
                roll = game.food_supply_ - 2;
                if (!game.finishFoodRoll())
                    throw std::runtime_error("mimic match roll completion rejected");
            } else if (!game.defense().isEmpty()) {
                if (!game.resolveDefense(QStringLiteral("mimic"), game.players_[1].animals[1].id))
                    throw std::runtime_error("mimic match defense rejected");
                redirected = true;
            } else if (game.phase_ == QStringLiteral("feeding")) {
                if (!attacked) {
                    if (!game.attackAnimal(game.players_[0].animals[0].id,
                                           game.players_[1].animals[0].id))
                        throw std::runtime_error("mimic match attack rejected");
                    attacked = true;
                } else {
                    const auto actions = EvolutionBot::feedingActions(game);
                    const auto it = std::find_if(actions.begin(), actions.end(), [](const auto& action) {
                        return action.kind == evolution_bot::Feed;
                    });
                    if (it != actions.end()) {
                        if (!EvolutionBot::apply(game, *it))
                            throw std::runtime_error("mimic match feeding rejected");
                    } else {
                        game.passFeeding();
                    }
                }
            } else {
                throw std::runtime_error("unexpected mimic match phase");
            }
        }
        if (!game.game_finished_ || !redirected)
            throw std::runtime_error("mimic match did not finish");
        QJsonArray scores, cards, discards;
        for (const auto& player : game.players_) {
            scores.append(player.score);
            QJsonArray playerCards, playerDiscard;
            for (const auto& animal : player.animals)
                playerCards.append(animal.card.id);
            for (const auto& card : player.discard)
                playerDiscard.append(card.id);
            cards.append(playerCards);
            discards.append(playerDiscard);
        }
        QJsonObject result;
        result.insert(QStringLiteral("die"), roll);
        result.insert(QStringLiteral("scores"), scores);
        result.insert(QStringLiteral("cards"), cards);
        result.insert(QStringLiteral("discards"), discards);
        result.insert(QStringLiteral("turn"), game.feeding_turn_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generatePiracyMatches(int count)
{
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.players_[0].hand = {{1, QStringLiteral("Водоплавающее"), {}},
                                 {3, QStringLiteral("Пиратство"), {}}};
        game.players_[1].hand = {{2, QStringLiteral("Водоплавающее"), {}},
                                 {4, QStringLiteral("Большой"), {}}};
        game.first_player_ = 1;
        game.active_player_ = 1;
        game.round_ = 1;
        game.final_round_ = true;
        game.next_animal_id_ = 1;
        game.phase_ = QStringLiteral("development");
        int roll = 0;
        bool fed = false, stolen = false;
        for (int step = 0; step < 100 && !game.game_finished_; ++step) {
            if (game.phase_ == QStringLiteral("transfer")) {
                game.acknowledgeTransfer();
            } else if (game.phase_ == QStringLiteral("development")) {
                auto& animals = game.players_[static_cast<std::size_t>(game.active_player_)].animals;
                if (animals.empty())
                    game.playAnimal(0);
                else
                    game.playTrait(0, animals[0].id, 0);
            } else if (game.phase_ == QStringLiteral("roll")) {
                if (!game.rollFood())
                    throw std::runtime_error("piracy match roll rejected");
                roll = game.food_supply_ - 2;
                if (!game.finishFoodRoll())
                    throw std::runtime_error("piracy match roll completion rejected");
            } else if (game.phase_ == QStringLiteral("feeding")) {
                const auto actions = EvolutionBot::feedingActions(game);
                const auto kind = fed && !stolen && game.active_player_ == 0
                    ? evolution_bot::Steal : evolution_bot::Feed;
                const auto it = std::find_if(actions.begin(), actions.end(), [kind](const auto& action) {
                    return action.kind == kind;
                });
                if (it != actions.end()) {
                    if (!EvolutionBot::apply(game, *it))
                        throw std::runtime_error("piracy match action rejected");
                    if (kind == evolution_bot::Steal)
                        stolen = true;
                    else
                        fed = true;
                } else {
                    game.passFeeding();
                }
            } else {
                throw std::runtime_error("unexpected piracy match phase");
            }
        }
        if (!game.game_finished_ || !stolen)
            throw std::runtime_error("piracy match did not finish");
        QJsonArray scores, cards, discards;
        for (const auto& player : game.players_) {
            scores.append(player.score);
            QJsonArray playerCards, playerDiscard;
            for (const auto& animal : player.animals)
                playerCards.append(animal.card.id);
            for (const auto& card : player.discard)
                playerDiscard.append(card.id);
            cards.append(playerCards);
            discards.append(playerDiscard);
        }
        QJsonObject result;
        result.insert(QStringLiteral("die"), roll);
        result.insert(QStringLiteral("scores"), scores);
        result.insert(QStringLiteral("cards"), cards);
        result.insert(QStringLiteral("discards"), discards);
        result.insert(QStringLiteral("turn"), game.feeding_turn_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generatePairMatches(int count, const QString& pairTrait)
{
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        const int owner = iteration % 2;
        game.players_[static_cast<std::size_t>(owner)].hand = {
            {1, QStringLiteral("Водоплавающее"), {}},
            {3, QStringLiteral("Водоплавающее"), {}},
            {5, pairTrait, {}}
        };
        game.players_[static_cast<std::size_t>(1 - owner)].hand = {
            {2, QStringLiteral("Водоплавающее"), {}}
        };
        game.first_player_ = owner;
        game.active_player_ = owner;
        game.round_ = 1;
        game.final_round_ = true;
        game.next_animal_id_ = 1;
        game.phase_ = QStringLiteral("development");
        int roll = 0;
        for (int step = 0; step < 100 && !game.game_finished_; ++step) {
            if (game.phase_ == QStringLiteral("transfer")) {
                game.acknowledgeTransfer();
            } else if (game.phase_ == QStringLiteral("development")) {
                const int player = game.active_player_;
                const auto& animals = game.players_[static_cast<std::size_t>(player)].animals;
                if (player == owner && animals.size() == 2) {
                    if (!game.playPairTrait(0, animals[0].id, animals[1].id, 0))
                        throw std::runtime_error("pair match trait rejected");
                } else {
                    game.playAnimal(0);
                }
            } else if (game.phase_ == QStringLiteral("roll")) {
                if (!game.rollFood())
                    throw std::runtime_error("pair match roll rejected");
                roll = game.food_supply_ - 2;
                if (!game.finishFoodRoll())
                    throw std::runtime_error("pair match roll completion rejected");
            } else if (game.phase_ == QStringLiteral("feeding")) {
                const auto actions = EvolutionBot::feedingActions(game);
                const auto it = std::find_if(actions.begin(), actions.end(), [](const auto& action) {
                    return action.kind == evolution_bot::Feed;
                });
                if (it != actions.end()) {
                    if (!EvolutionBot::apply(game, *it))
                        throw std::runtime_error("pair match feeding rejected");
                } else {
                    game.passFeeding();
                }
            } else {
                throw std::runtime_error("unexpected pair match phase");
            }
        }
        if (!game.game_finished_)
            throw std::runtime_error("pair match did not finish");
        QJsonArray scores, cards, discards;
        for (const auto& player : game.players_) {
            scores.append(player.score);
            QJsonArray playerCards, playerDiscard;
            for (const auto& animal : player.animals)
                playerCards.append(animal.card.id);
            for (const auto& card : player.discard)
                playerDiscard.append(card.id);
            cards.append(playerCards);
            discards.append(playerDiscard);
        }
        QJsonObject result;
        result.insert(QStringLiteral("owner"), owner);
        result.insert(QStringLiteral("die"), roll);
        result.insert(QStringLiteral("scores"), scores);
        result.insert(QStringLiteral("cards"), cards);
        result.insert(QStringLiteral("discards"), discards);
        result.insert(QStringLiteral("turn"), game.feeding_turn_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateSimpleMatches(int count)
{
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.players_[0].hand.push_back({1, QStringLiteral("Водоплавающее"), {}});
        game.players_[1].hand.push_back({2, QStringLiteral("Водоплавающее"), {}});
        game.first_player_ = 0;
        game.active_player_ = 0;
        game.round_ = 1;
        game.final_round_ = true;
        game.next_animal_id_ = 1;
        game.phase_ = QStringLiteral("development");
        int roll = 0;
        for (int step = 0; step < 100 && !game.game_finished_; ++step) {
            if (game.phase_ == QStringLiteral("transfer")) {
                game.acknowledgeTransfer();
            } else if (game.phase_ == QStringLiteral("development")) {
                game.playAnimal(0);
            } else if (game.phase_ == QStringLiteral("roll")) {
                if (!game.rollFood())
                    throw std::runtime_error("simple match roll rejected");
                roll = game.food_supply_ - 2;
                if (!game.finishFoodRoll())
                    throw std::runtime_error("simple match roll completion rejected");
            } else if (game.phase_ == QStringLiteral("feeding")) {
                const auto actions = EvolutionBot::feedingActions(game);
                const auto it = std::find_if(actions.begin(), actions.end(), [](const auto& action) {
                    return action.kind == evolution_bot::Feed;
                });
                if (it != actions.end()) {
                    if (!EvolutionBot::apply(game, *it))
                        throw std::runtime_error("simple match feeding rejected");
                } else {
                    game.passFeeding();
                }
            } else {
                throw std::runtime_error("unexpected simple match phase");
            }
        }
        if (!game.game_finished_)
            throw std::runtime_error("simple match did not finish");
        QJsonArray scores, cards, discards;
        for (const auto& player : game.players_) {
            scores.append(player.score);
            QJsonArray playerCards;
            for (const auto& animal : player.animals)
                playerCards.append(animal.card.id);
            cards.append(playerCards);
            discards.append(static_cast<int>(player.discard.size()));
        }
        QJsonObject result;
        result.insert(QStringLiteral("die"), roll);
        result.insert(QStringLiteral("scores"), scores);
        result.insert(QStringLiteral("cards"), cards);
        result.insert(QStringLiteral("discards"), discards);
        result.insert(QStringLiteral("turn"), game.feeding_turn_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateFeedingStart(int count)
{
    std::mt19937 rng(91435);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        const int players = 2 + pick(3);
        game.players_.resize(static_cast<std::size_t>(players));
        game.first_player_ = pick(players);
        game.active_player_ = pick(players);
        game.feeding_turn_ = pick(100);
        game.food_supply_ = pick(10);
        game.consecutive_passes_ = pick(5);
        game.feeding_action_done_ = pick(2);
        game.feeding_turn_changed_ = pick(2);
        QJsonObject result;
        result.insert(QStringLiteral("first"), game.first_player_);
        result.insert(QStringLiteral("turn"), game.feeding_turn_);
        result.insert(QStringLiteral("supply"), game.food_supply_);
        result.insert(QStringLiteral("passes"), game.consecutive_passes_);
        result.insert(QStringLiteral("done"), game.feeding_action_done_);
        result.insert(QStringLiteral("changed"), game.feeding_turn_changed_);
        game.beginFeeding();
        result.insert(QStringLiteral("activeAfter"), game.active_player_);
        result.insert(QStringLiteral("turnAfter"), game.feeding_turn_);
        result.insert(QStringLiteral("supplyAfter"), game.food_supply_);
        result.insert(QStringLiteral("passesAfter"), game.consecutive_passes_);
        result.insert(QStringLiteral("doneAfter"), game.feeding_action_done_);
        result.insert(QStringLiteral("changedAfter"), game.feeding_turn_changed_);
        result.insert(QStringLiteral("rollPhase"), game.phase_ == QStringLiteral("roll"));
        game.rollFood();
        result.insert(QStringLiteral("players"), players);
        result.insert(QStringLiteral("roll"), game.food_roll_);
        result.insert(QStringLiteral("rolledSupply"), game.food_supply_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generatePiracy(int count)
{
    std::mt19937 rng(7891);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    const std::array<QString, 4> names = {{QStringLiteral("Пиратство"),
        QStringLiteral("Паразит"), QStringLiteral("Большой"), QStringLiteral("Жировой запас")}};
    const std::array<int, 4> ids = {{9, 4, 2, 19}};
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.phase_ = QStringLiteral("feeding");
        game.active_player_ = pick(2);
        game.round_ = 4;
        game.feeding_turn_changed_ = pick(2);
        const bool changed = game.feeding_turn_changed_;
        QJsonArray initial;
        for (int player = 0; player < 2; ++player) {
            EvolutionGame::Animal animal;
            animal.id = player + 1;
            animal.food = pick(5);
            animal.lightFood = pick(animal.food + 1);
            animal.sleeping = pick(5) == 0;
            QJsonArray traits, stored, rounds;
            for (int slot = 0; slot < 3; ++slot) {
                const int type = pick(4);
                EvolutionGame::AppliedTrait trait;
                trait.card = {100 + player * 3 + slot, names[static_cast<std::size_t>(type)], {}};
                trait.fatStored = type == 3 && pick(2);
                trait.lastUsedRound = pick(2) ? 4 : 3;
                animal.traits.push_back(trait);
                traits.append(ids[static_cast<std::size_t>(type)]);
                stored.append(trait.fatStored);
                rounds.append(trait.lastUsedRound);
            }
            QJsonObject data;
            data.insert(QStringLiteral("food"), animal.food);
            data.insert(QStringLiteral("light"), animal.lightFood);
            data.insert(QStringLiteral("sleeping"), animal.sleeping);
            data.insert(QStringLiteral("traits"), traits);
            data.insert(QStringLiteral("stored"), stored);
            data.insert(QStringLiteral("rounds"), rounds);
            initial.append(data);
            game.players_[static_cast<std::size_t>(player)].animals.push_back(animal);
        }
        int pairFirst = -1, pairSecond = -1;
        if (pick(2)) {
            pairFirst = pick(2);
            pairSecond = 1 - pairFirst;
            EvolutionGame::PairTrait pair;
            pair.card = {300, QStringLiteral("Симбиоз"), {}};
            pair.firstId = pairFirst + 1;
            pair.secondId = pairSecond + 1;
            game.pairs_.push_back(pair);
        }
        const int pirate = pick(3), target = pick(3);
        const bool light = pick(2);
        const bool success = game.stealFood(pirate + 1, target + 1, light);
        QJsonArray after;
        for (const auto& player : game.players_) {
            const auto& animal = player.animals.front();
            QJsonObject data;
            data.insert(QStringLiteral("food"), animal.food);
            data.insert(QStringLiteral("light"), animal.lightFood);
            QJsonArray stored, rounds;
            for (const auto& trait : animal.traits) {
                stored.append(trait.fatStored);
                rounds.append(trait.lastUsedRound);
            }
            data.insert(QStringLiteral("stored"), stored);
            data.insert(QStringLiteral("rounds"), rounds);
            after.append(data);
        }
        QJsonObject result;
        result.insert(QStringLiteral("before"), initial);
        result.insert(QStringLiteral("after"), after);
        result.insert(QStringLiteral("pirate"), pirate);
        result.insert(QStringLiteral("target"), target);
        result.insert(QStringLiteral("active"), game.active_player_);
        result.insert(QStringLiteral("pairFirst"), pairFirst);
        result.insert(QStringLiteral("pairSecond"), pairSecond);
        result.insert(QStringLiteral("tokenLight"), light);
        result.insert(QStringLiteral("changed"), changed);
        result.insert(QStringLiteral("changedAfter"), game.feeding_turn_changed_);
        result.insert(QStringLiteral("success"), success);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateActivate(int count)
{
    std::mt19937 rng(55603);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.phase_ = QStringLiteral("feeding");
        game.active_player_ = pick(2);
        game.feeding_turn_ = 5;
        game.round_ = 4;
        game.final_round_ = pick(2);
        game.food_supply_ = pick(4);
        game.feeding_turn_changed_ = pick(2);
        QJsonArray initial;
        for (int player = 0; player < 2; ++player) {
            EvolutionGame::Animal animal;
            animal.id = player + 1;
            animal.sleeping = pick(2);
            QJsonArray traits, turns, rounds;
            for (int slot = 0; slot < 2; ++slot) {
                EvolutionGame::AppliedTrait trait;
                const int type = pick(3);
                const QString name = type == 0 ? QStringLiteral("Топотун") :
                    type == 1 ? QStringLiteral("Спячка") : QStringLiteral("Большой");
                trait.card = {100 + player * 2 + slot, name, {}};
                trait.lastUsedTurn = pick(2) ? 5 : 4;
                trait.lastUsedRound = pick(3) ? 2 : 3;
                animal.traits.push_back(trait);
                traits.append(type == 0 ? 12 : type == 1 ? 13 : 2);
                turns.append(trait.lastUsedTurn);
                rounds.append(trait.lastUsedRound);
            }
            QJsonObject data;
            data.insert(QStringLiteral("sleeping"), animal.sleeping);
            data.insert(QStringLiteral("traits"), traits);
            data.insert(QStringLiteral("turns"), turns);
            data.insert(QStringLiteral("rounds"), rounds);
            initial.append(data);
            game.players_[static_cast<std::size_t>(player)].animals.push_back(animal);
        }
        const int target = pick(3), slot = pick(3);
        const int supply = game.food_supply_;
        const bool changed = game.feeding_turn_changed_;
        const bool success = game.activateTrait(target + 1, 100 + target * 2 + slot);
        QJsonArray after;
        for (const auto& player : game.players_) {
            const auto& animal = player.animals.front();
            QJsonObject data;
            data.insert(QStringLiteral("sleeping"), animal.sleeping);
            QJsonArray turns, rounds;
            for (const auto& trait : animal.traits) {
                turns.append(trait.lastUsedTurn);
                rounds.append(trait.lastUsedRound);
            }
            data.insert(QStringLiteral("turns"), turns);
            data.insert(QStringLiteral("rounds"), rounds);
            after.append(data);
        }
        QJsonObject result;
        result.insert(QStringLiteral("before"), initial);
        result.insert(QStringLiteral("after"), after);
        result.insert(QStringLiteral("target"), target);
        result.insert(QStringLiteral("slot"), slot);
        result.insert(QStringLiteral("active"), game.active_player_);
        result.insert(QStringLiteral("final"), game.final_round_);
        result.insert(QStringLiteral("supply"), supply);
        result.insert(QStringLiteral("changed"), changed);
        result.insert(QStringLiteral("supplyAfter"), game.food_supply_);
        result.insert(QStringLiteral("changedAfter"), game.feeding_turn_changed_);
        result.insert(QStringLiteral("success"), success);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generatePairOptions(int count)
{
    std::mt19937 rng(74419);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    const std::array<QString, 3> pairNames = {{QStringLiteral("Сотрудничество"),
        QStringLiteral("Взаимодействие"), QStringLiteral("Симбиоз")}};
    const std::array<int, 3> pairIds = {{3, 11, 8}};
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(4);
        game.active_player_ = pick(4);
        game.feeding_turn_ = 5;
        game.food_supply_ = pick(4);
        QJsonArray animals, pairs, events;
        for (int player = 0; player < 4; ++player) {
            EvolutionGame::Animal animal;
            animal.id = player + 1;
            animal.food = pick(4);
            animal.sleeping = pick(5) == 0;
            QJsonArray traits, stored;
            if (pick(2)) {
                EvolutionGame::AppliedTrait trait;
                trait.card = {player + 10, QStringLiteral("Жировой запас"), {}};
                trait.fatStored = pick(2);
                animal.traits.push_back(trait);
                traits.append(19);
                stored.append(trait.fatStored);
            }
            QJsonObject row;
            row.insert(QStringLiteral("food"), animal.food);
            row.insert(QStringLiteral("sleeping"), animal.sleeping);
            row.insert(QStringLiteral("traits"), traits);
            row.insert(QStringLiteral("stored"), stored);
            animals.append(row);
            game.players_[static_cast<std::size_t>(player)].animals.push_back(animal);
        }
        const int nPairs = pick(6);
        for (int index = 0; index < nPairs; ++index) {
            const int type = pick(3);
            const int first = pick(4);
            const int second = (first + 1 + pick(3)) % 4;
            EvolutionGame::PairTrait pair;
            pair.card = {100 + index, pairNames[static_cast<std::size_t>(type)], {}};
            pair.firstId = first + 1;
            pair.secondId = second + 1;
            pair.lastUsedTurn = pick(3) ? -1 : 5;
            game.pairs_.push_back(pair);
            QJsonArray row;
            row.append(first);
            row.append(second);
            row.append(pairIds[static_cast<std::size_t>(type)]);
            row.append(pair.lastUsedTurn);
            pairs.append(row);
        }
        const int nEvents = pick(6);
        for (int index = 0; index < nEvents; ++index) {
            const int animal = pick(4);
            const bool supply = pick(2);
            game.food_events_.push_back({animal + 1, supply});
            QJsonArray row;
            row.append(animal);
            row.append(supply);
            events.append(row);
        }
        const auto initialPlayers = game.players_;
        const auto initialPairs = game.pairs_;
        QJsonArray options;
        const QVariantList available = game.pairOptions();
        for (const QVariant& item : available) {
            const QVariantMap option = item.toMap();
            QJsonArray row;
            row.append(option.value(QStringLiteral("event")).toInt());
            row.append(option.value(QStringLiteral("id")).toInt() - 100);
            options.append(row);
        }
        const int initialSupply = game.food_supply_;
        bool resolved = false;
        if (!available.isEmpty()) {
            const QVariantMap option = available.first().toMap();
            resolved = game.resolvePair(option.value(QStringLiteral("id")).toInt(),
                                        option.value(QStringLiteral("source")).toInt());
        }
        QJsonArray afterAnimals, afterPairs, afterEvents;
        for (const auto& player : game.players_) {
            const auto& animal = player.animals.front();
            QJsonArray row;
            row.append(animal.food);
            row.append(animal.lightFood);
            row.append(!animal.traits.empty() && animal.traits.front().fatStored);
            afterAnimals.append(row);
        }
        for (const auto& pair : game.pairs_)
            afterPairs.append(pair.lastUsedTurn);
        for (const auto& event : game.food_events_) {
            QJsonArray row;
            row.append(event.animalId - 1);
            row.append(event.fromSupply);
            afterEvents.append(row);
        }
        const int afterSupply = game.food_supply_;
        game.processPairEffects();
        QJsonArray chainAnimals, chainPairs;
        for (const auto& player : game.players_) {
            const auto& animal = player.animals.front();
            QJsonArray row;
            row.append(animal.food);
            row.append(animal.lightFood);
            row.append(!animal.traits.empty() && animal.traits.front().fatStored);
            chainAnimals.append(row);
        }
        for (const auto& pair : game.pairs_)
            chainPairs.append(pair.lastUsedTurn);
        const int chainSupply = game.food_supply_;
        const int chainEvents = static_cast<int>(game.food_events_.size());
        game.players_ = initialPlayers;
        game.pairs_ = initialPairs;
        game.food_events_.clear();
        game.food_supply_ = initialSupply;
        game.phase_ = QStringLiteral("feeding");
        const int feedTarget = pick(5);
        const bool done = pick(3) == 0;
        const bool changed = pick(2);
        game.feeding_action_done_ = done;
        game.feeding_turn_changed_ = changed;
        game.feedAnimal(feedTarget + 1);
        QJsonArray fedAnimals, fedPairs;
        for (const auto& player : game.players_) {
            const auto& animal = player.animals.front();
            QJsonArray row;
            row.append(animal.food);
            row.append(animal.lightFood);
            row.append(!animal.traits.empty() && animal.traits.front().fatStored);
            fedAnimals.append(row);
        }
        for (const auto& pair : game.pairs_)
            fedPairs.append(pair.lastUsedTurn);
        QJsonObject result;
        result.insert(QStringLiteral("animals"), animals);
        result.insert(QStringLiteral("pairs"), pairs);
        result.insert(QStringLiteral("events"), events);
        result.insert(QStringLiteral("active"), game.active_player_);
        result.insert(QStringLiteral("supply"), initialSupply);
        result.insert(QStringLiteral("options"), options);
        result.insert(QStringLiteral("resolved"), resolved);
        result.insert(QStringLiteral("afterAnimals"), afterAnimals);
        result.insert(QStringLiteral("afterPairs"), afterPairs);
        result.insert(QStringLiteral("afterEvents"), afterEvents);
        result.insert(QStringLiteral("afterSupply"), afterSupply);
        result.insert(QStringLiteral("chainAnimals"), chainAnimals);
        result.insert(QStringLiteral("chainPairs"), chainPairs);
        result.insert(QStringLiteral("chainSupply"), chainSupply);
        result.insert(QStringLiteral("chainEvents"), chainEvents);
        result.insert(QStringLiteral("feedTarget"), feedTarget);
        result.insert(QStringLiteral("feedDone"), done);
        result.insert(QStringLiteral("feedChanged"), changed);
        result.insert(QStringLiteral("feedAnimals"), fedAnimals);
        result.insert(QStringLiteral("feedPairs"), fedPairs);
        result.insert(QStringLiteral("feedSupply"), game.food_supply_);
        result.insert(QStringLiteral("feedDoneAfter"), game.feeding_action_done_);
        result.insert(QStringLiteral("feedChangedAfter"), game.feeding_turn_changed_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateFood(int count)
{
    std::mt19937 rng(30867);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    const std::array<QString, 5> names = {{QStringLiteral("Большой"),
        QStringLiteral("Паразит"), QStringLiteral("Хищник"),
        QStringLiteral("Жировой запас"), QStringLiteral("Жировой запас")}};
    const std::array<int, 5> ids = {{2, 4, 18, 19, 19}};
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        QJsonArray initial;
        for (int player = 0; player < 2; ++player) {
            EvolutionGame::Animal animal;
            animal.id = player + 1;
            animal.food = pick(6);
            animal.lightFood = pick(animal.food + 1);
            animal.sleeping = pick(5) == 0;
            QJsonArray traitIds, stored;
            for (int i = 0; i < 5; ++i) {
                if (!pick(2))
                    continue;
                EvolutionGame::AppliedTrait trait;
                trait.card = {i + 1, names[static_cast<std::size_t>(i)], {}};
                trait.fatStored = ids[static_cast<std::size_t>(i)] == 19 && pick(2);
                animal.traits.push_back(trait);
                traitIds.append(ids[static_cast<std::size_t>(i)]);
                stored.append(trait.fatStored);
            }
            QJsonObject data;
            data.insert(QStringLiteral("food"), animal.food);
            data.insert(QStringLiteral("light"), animal.lightFood);
            data.insert(QStringLiteral("sleeping"), animal.sleeping);
            data.insert(QStringLiteral("traits"), traitIds);
            data.insert(QStringLiteral("stored"), stored);
            initial.append(data);
            game.players_[static_cast<std::size_t>(player)].animals.push_back(animal);
        }
        int pairFirst = -1, pairSecond = -1;
        if (pick(2)) {
            pairFirst = pick(2);
            pairSecond = 1 - pairFirst;
            EvolutionGame::PairTrait pair;
            pair.card = {20, QStringLiteral("Симбиоз"), {}};
            pair.firstId = pairFirst + 1;
            pair.secondId = pairSecond + 1;
            game.pairs_.push_back(pair);
        }
        const int target = pick(3);
        const bool light = pick(2);
        const auto initialPlayers = game.players_;
        const int active = pick(2);
        const int amount = pick(5);
        const bool done = pick(2) != 0;
        const bool changed = pick(2) != 0;
        game.phase_ = QStringLiteral("feeding");
        game.active_player_ = active;
        game.feeding_action_done_ = done;
        game.feeding_turn_changed_ = changed;
        const bool fatSuccess = game.useFat(target + 1, amount);
        QJsonArray fatResult;
        for (const auto& player : game.players_) {
            const auto& animal = player.animals.front();
            QJsonObject data;
            data.insert(QStringLiteral("food"), animal.food);
            QJsonArray stored;
            for (const auto& trait : animal.traits)
                stored.append(trait.fatStored);
            data.insert(QStringLiteral("stored"), stored);
            fatResult.append(data);
        }
        const bool fatDone = game.feeding_action_done_;
        const bool fatChanged = game.feeding_turn_changed_;
        game.players_ = initialPlayers;
        game.food_events_.clear();
        const int supply = pick(4);
        game.food_supply_ = supply;
        game.feeding_action_done_ = done;
        game.feeding_turn_changed_ = changed;
        game.feedAnimal(target + 1);
        QJsonArray feedResult;
        for (const auto& player : game.players_) {
            const auto& animal = player.animals.front();
            QJsonObject data;
            data.insert(QStringLiteral("food"), animal.food);
            data.insert(QStringLiteral("light"), animal.lightFood);
            QJsonArray stored;
            for (const auto& trait : animal.traits)
                stored.append(trait.fatStored);
            data.insert(QStringLiteral("stored"), stored);
            feedResult.append(data);
        }
        const int feedSupply = game.food_supply_;
        const bool feedDone = game.feeding_action_done_;
        const bool feedChanged = game.feeding_turn_changed_;
        game.players_ = initialPlayers;
        game.food_events_.clear();
        const bool success = game.giveFood(target + 1, light, false);
        QJsonArray result;
        for (const auto& player : game.players_) {
            const auto& animal = player.animals.front();
            QJsonObject data;
            data.insert(QStringLiteral("food"), animal.food);
            data.insert(QStringLiteral("light"), animal.lightFood);
            QJsonArray stored;
            for (const auto& trait : animal.traits)
                stored.append(trait.fatStored);
            data.insert(QStringLiteral("stored"), stored);
            result.append(data);
        }
        QJsonObject row;
        row.insert(QStringLiteral("before"), initial);
        row.insert(QStringLiteral("after"), result);
        row.insert(QStringLiteral("pairFirst"), pairFirst);
        row.insert(QStringLiteral("pairSecond"), pairSecond);
        row.insert(QStringLiteral("target"), target);
        row.insert(QStringLiteral("light"), light);
        row.insert(QStringLiteral("success"), success);
        row.insert(QStringLiteral("events"), static_cast<int>(game.food_events_.size()));
        row.insert(QStringLiteral("fatAfter"), fatResult);
        row.insert(QStringLiteral("fatActive"), active);
        row.insert(QStringLiteral("fatAmount"), amount);
        row.insert(QStringLiteral("fatDone"), done);
        row.insert(QStringLiteral("fatChanged"), changed);
        row.insert(QStringLiteral("fatDoneAfter"), fatDone);
        row.insert(QStringLiteral("fatChangedAfter"), fatChanged);
        row.insert(QStringLiteral("fatSuccess"), fatSuccess);
        row.insert(QStringLiteral("feedAfter"), feedResult);
        row.insert(QStringLiteral("supply"), supply);
        row.insert(QStringLiteral("feedSupplyAfter"), feedSupply);
        row.insert(QStringLiteral("feedDoneAfter"), feedDone);
        row.insert(QStringLiteral("feedChangedAfter"), feedChanged);
        std::cout << QJsonDocument(row).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

QJsonObject EvolutionSimulator::nextRoundState(const EvolutionGame& game)
{
    QJsonObject result;
    result.insert(QStringLiteral("round"), game.round_);
    result.insert(QStringLiteral("first"), game.first_player_);
    result.insert(QStringLiteral("active"), game.active_player_);
    result.insert(QStringLiteral("deck"), static_cast<int>(game.deck_.size()));
    result.insert(QStringLiteral("final"), game.final_round_);
    result.insert(QStringLiteral("finished"), game.game_finished_);
    result.insert(QStringLiteral("passes"), game.consecutive_passes_);
    result.insert(QStringLiteral("done"), game.feeding_action_done_);
    result.insert(QStringLiteral("changed"), game.feeding_turn_changed_);
    result.insert(QStringLiteral("supply"), game.food_supply_);
    QJsonArray players;
    for (const auto& player : game.players_) {
        QJsonObject row;
        row.insert(QStringLiteral("passed"), player.passedDevelopment);
        QJsonArray animals;
        for (const auto& animal : player.animals) {
            QJsonArray entry;
            entry.append(animal.food);
            entry.append(animal.lightFood);
            entry.append(animal.predatorUsed);
            entry.append(animal.poisoned);
            entry.append(animal.sleeping);
            animals.append(entry);
        }
        row.insert(QStringLiteral("animals"), animals);
        players.append(row);
    }
    result.insert(QStringLiteral("players"), players);
    return result;
}

void EvolutionSimulator::generateNextRounds(int count)
{
    std::mt19937 rng(81628);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        const int players = 2 + pick(3);
        game.players_.resize(static_cast<std::size_t>(players));
        game.phase_ = QStringLiteral("result");
        game.round_ = 1 + pick(10);
        game.first_player_ = pick(players);
        game.active_player_ = pick(players);
        game.final_round_ = pick(2) != 0;
        game.game_finished_ = pick(2) != 0;
        game.consecutive_passes_ = pick(players + 1);
        game.feeding_action_done_ = pick(2) != 0;
        game.feeding_turn_changed_ = pick(2) != 0;
        game.food_supply_ = pick(8);
        const int deckSize = pick(5);
        for (int d = 0; d < deckSize; ++d)
            game.deck_.push_back({d + 1, QStringLiteral("Большой"), {}});
        for (auto& player : game.players_) {
            player.passedDevelopment = pick(2) != 0;
            const int animals = pick(4);
            for (int i = 0; i < animals; ++i) {
                EvolutionGame::Animal animal;
                animal.food = pick(6);
                animal.lightFood = pick(animal.food + 1);
                animal.predatorUsed = pick(2) != 0;
                animal.poisoned = pick(2) != 0;
                animal.sleeping = pick(2) != 0;
                player.animals.push_back(animal);
            }
        }
        QJsonObject result;
        result.insert(QStringLiteral("before"), nextRoundState(game));
        game.nextRound();
        result.insert(QStringLiteral("after"), nextRoundState(game));
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateCatalog()
{
    const std::array<QString, 19> names = {{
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
    auto traitId = [&names](const QString& name) {
        for (std::size_t i = 0; i < names.size(); ++i)
            if (names[i] == name)
                return static_cast<int>(i) + 1;
        return 0;
    };
    for (int players = 2; players <= 4; ++players) {
        EvolutionGame game(nullptr, false);
        game.createDeck(players);
        QJsonArray cards;
        for (const auto& card : game.deck_) {
            QJsonArray entry;
            entry.append(card.id);
            entry.append(traitId(card.trait));
            entry.append(traitId(card.secondaryTrait));
            cards.append(entry);
        }
        QJsonObject result;
        result.insert(QStringLiteral("players"), players);
        result.insert(QStringLiteral("cards"), cards);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

QJsonObject EvolutionSimulator::developmentState(const EvolutionGame& game)
{
    const std::array<QString, 6> names = {{
        QStringLiteral("Большой"), QStringLiteral("Паразит"), QStringLiteral("Хищник"),
        QStringLiteral("Падальщик"), QStringLiteral("Жировой запас"), QStringLiteral("Симбиоз")
    }};
    const std::array<int, 6> ids = {{2, 4, 18, 7, 19, 8}};
    auto traitId = [&names, &ids](const QString& name) {
        for (std::size_t i = 0; i < names.size(); ++i)
            if (names[i] == name)
                return ids[i];
        return 0;
    };
    QJsonArray hands;
    QJsonArray boards;
    for (const auto& player : game.players_) {
        QJsonArray hand;
        for (const auto& card : player.hand) {
            QJsonArray entry;
            entry.append(card.id);
            entry.append(traitId(card.trait));
            entry.append(traitId(card.secondaryTrait));
            hand.append(entry);
        }
        hands.append(hand);
        QJsonArray board;
        for (const auto& animal : player.animals) {
            QJsonObject entry;
            entry.insert(QStringLiteral("card"), animal.card.id);
            QJsonArray traits;
            for (const auto& trait : animal.traits) {
                QJsonArray item;
                item.append(trait.card.id);
                item.append(traitId(trait.name()));
                traits.append(item);
            }
            entry.insert(QStringLiteral("traits"), traits);
            board.append(entry);
        }
        boards.append(board);
    }
    QJsonArray pairs;
    for (const auto& pair : game.pairs_) {
        int firstOwner = -1;
        int secondOwner = -1;
        const int first = game.findAnimal(pair.firstId, &firstOwner);
        const int second = game.findAnimal(pair.secondId, &secondOwner);
        QJsonArray entry;
        entry.append(firstOwner * 3 + first);
        entry.append(secondOwner * 3 + second);
        entry.append(traitId(pair.name()));
        entry.append(pair.card.id);
        pairs.append(entry);
    }
    QJsonObject state;
    state.insert(QStringLiteral("hands"), hands);
    state.insert(QStringLiteral("boards"), boards);
    state.insert(QStringLiteral("pairs"), pairs);
    return state;
}

void EvolutionSimulator::generateDevelopment(int count)
{
    const std::array<QString, 6> names = {{
        QStringLiteral("Большой"), QStringLiteral("Паразит"), QStringLiteral("Хищник"),
        QStringLiteral("Падальщик"), QStringLiteral("Жировой запас"), QStringLiteral("Симбиоз")
    }};
    std::mt19937 rng(81627);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.phase_ = QStringLiteral("development");
        game.round_ = 1;
        game.active_player_ = 0;
        int nextId = 1;
        for (auto& player : game.players_) {
            const int handSize = 1 + pick(4);
            for (int i = 0; i < handSize; ++i)
                player.hand.push_back({nextId++, names[static_cast<std::size_t>(pick(6))],
                                       pick(2) ? names[static_cast<std::size_t>(pick(6))] : QString()});
            const int animalCount = pick(3);
            for (int i = 0; i < animalCount; ++i) {
                EvolutionGame::Animal animal;
                animal.id = nextId++;
                animal.card.id = nextId++;
                if (pick(2)) {
                    EvolutionGame::AppliedTrait trait;
                    trait.card.id = nextId++;
                    trait.card.trait = names[static_cast<std::size_t>(pick(5))];
                    animal.traits.push_back(trait);
                }
                player.animals.push_back(animal);
            }
        }
        const auto actions = EvolutionBot::developmentActions(game);
        const auto action = actions[static_cast<std::size_t>(pick(static_cast<int>(actions.size())))];
        auto flatAnimal = [&game](int id) {
            int owner = -1;
            const int index = game.findAnimal(id, &owner);
            return index < 0 ? -1 : owner * 3 + index;
        };
        QJsonObject result;
        result.insert(QStringLiteral("before"), developmentState(game));
        result.insert(QStringLiteral("kind"), static_cast<int>(action.kind));
        result.insert(QStringLiteral("card"), action.card);
        result.insert(QStringLiteral("property"), action.property);
        result.insert(QStringLiteral("first"), flatAnimal(action.first));
        result.insert(QStringLiteral("second"), flatAnimal(action.second));
        if (!EvolutionBot::apply(game, action))
            throw std::runtime_error("generated development action was rejected");
        result.insert(QStringLiteral("after"), developmentState(game));
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateDeal(int count)
{
    std::mt19937 rng(81626);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        const int playerCount = 2 + pick(3);
        game.players_.resize(static_cast<std::size_t>(playerCount));
        game.first_player_ = pick(playerCount);
        game.round_ = 1;
        game.phase_ = QStringLiteral("feeding");
        QJsonArray initialHands;
        QJsonArray survivors;
        int nextId = 1;
        for (auto& player : game.players_) {
            QJsonArray hand;
            const int handSize = pick(5);
            for (int i = 0; i < handSize; ++i) {
                player.hand.push_back({nextId, QStringLiteral("Большой"), {}});
                hand.append(nextId++);
            }
            initialHands.append(hand);
            const int animalCount = pick(5);
            survivors.append(animalCount);
            for (int i = 0; i < animalCount; ++i) {
                EvolutionGame::Animal animal;
                animal.id = nextId++;
                animal.card.id = nextId++;
                animal.food = 1;
                player.animals.push_back(animal);
            }
        }
        QJsonArray deck;
        const int deckSize = pick(25);
        for (int i = 0; i < deckSize; ++i) {
            game.deck_.push_back({nextId, QStringLiteral("Большой"), {}});
            deck.append(nextId++);
        }
        QJsonObject result;
        result.insert(QStringLiteral("hands"), initialHands);
        result.insert(QStringLiteral("survivors"), survivors);
        result.insert(QStringLiteral("deck"), deck);
        result.insert(QStringLiteral("first"), game.first_player_);
        game.finishRound();
        QJsonArray resultHands;
        for (const auto& player : game.players_) {
            QJsonArray hand;
            for (const auto& card : player.hand)
                hand.append(card.id);
            resultHands.append(hand);
        }
        result.insert(QStringLiteral("result_hands"), resultHands);
        result.insert(QStringLiteral("remaining"), static_cast<int>(game.deck_.size()));
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateTurns(int count)
{
    std::mt19937 rng(81625);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        const int countPlayers = 2 + pick(3);
        game.players_.resize(static_cast<std::size_t>(countPlayers));
        game.phase_ = QStringLiteral("development");
        game.active_player_ = pick(countPlayers);
        game.first_player_ = pick(countPlayers);
        QJsonArray hands;
        QJsonArray passed;
        for (auto& player : game.players_) {
            const int size = pick(4);
            for (int i = 0; i < size; ++i)
                player.hand.push_back({i + 1, QStringLiteral("Большой"), {}});
            player.passedDevelopment = pick(2) != 0;
            hands.append(size);
            passed.append(player.passedDevelopment);
        }
        QJsonObject result;
        result.insert(QStringLiteral("hands"), hands);
        result.insert(QStringLiteral("passed"), passed);
        result.insert(QStringLiteral("active"), game.active_player_);
        result.insert(QStringLiteral("first"), game.first_player_);
        game.advanceDevelopment();
        QJsonArray finalPassed;
        for (const auto& player : game.players_)
            finalPassed.append(player.passedDevelopment);
        result.insert(QStringLiteral("result_passed"), finalPassed);
        result.insert(QStringLiteral("result_finished"), game.phase_ == QStringLiteral("roll"));
        result.insert(QStringLiteral("result_active"), game.active_player_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generate(int count, bool full)
{
    const std::array<QString, 6> names = {{
        QStringLiteral("Большой"), QStringLiteral("Паразит"), QStringLiteral("Хищник"),
        QStringLiteral("Водоплавающее"), QStringLiteral("Быстрое"), QStringLiteral("Спячка")
    }};
    const std::array<int, 6> ids = {{2, 4, 18, 1, 5, 13}};
    std::mt19937 rng(81623);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        const int playerCount = 2 + pick(3);
        game.players_.resize(static_cast<std::size_t>(playerCount));
        game.round_ = 1;
        game.final_round_ = true;
        game.phase_ = QStringLiteral("feeding");
        QJsonArray animals;
        std::vector<std::pair<int, int>> animalIds;
        int nextId = 1;
        for (int player = 0; player < playerCount; ++player) {
            const int animalCount = pick(5);
            for (int a = 0; a < animalCount; ++a) {
                EvolutionGame::Animal animal;
                animal.id = nextId++;
                animal.card.id = nextId++;
                animal.food = pick(7);
                animal.sleeping = pick(5) == 0;
                animal.poisoned = pick(7) == 0;
                QJsonArray traitIds;
                QJsonArray traitCards;
                for (std::size_t trait = 0; trait < names.size(); ++trait) {
                    if (pick(3) != 0)
                        continue;
                    EvolutionGame::AppliedTrait applied;
                    applied.card.id = nextId++;
                    applied.card.trait = names[trait];
                    animal.traits.push_back(applied);
                    traitIds.append(ids[trait]);
                    traitCards.append(applied.card.id);
                }
                QJsonObject entry;
                entry.insert(QStringLiteral("food"), animal.food);
                entry.insert(QStringLiteral("sleeping"), animal.sleeping);
                entry.insert(QStringLiteral("poisoned"), animal.poisoned);
                entry.insert(QStringLiteral("traits"), traitIds);
                entry.insert(QStringLiteral("card"), animal.card.id);
                entry.insert(QStringLiteral("trait_cards"), traitCards);
                entry.insert(QStringLiteral("owner"), player);
                animals.append(entry);
                animalIds.emplace_back(animal.id, player);
                game.players_[static_cast<std::size_t>(player)].animals.push_back(animal);
            }
        }
        QJsonArray pairs;
        std::vector<int> pairIds;
        const int pairCount = animalIds.size() > 1 ? pick(8) : 0;
        for (int p = 0; p < pairCount; ++p) {
            const int first = pick(static_cast<int>(animalIds.size()));
            int second = pick(static_cast<int>(animalIds.size()) - 1);
            if (second >= first)
                ++second;
            EvolutionGame::PairTrait pair;
            pair.card.id = nextId++;
            pair.card.trait = QStringLiteral("Сотрудничество");
            pair.firstId = animalIds[static_cast<std::size_t>(first)].first;
            pair.secondId = animalIds[static_cast<std::size_t>(second)].first;
            game.pairs_.push_back(pair);
            pairIds.push_back(pair.card.id);
            QJsonArray edge;
            edge.append(first);
            edge.append(second);
            pairs.append(edge);
        }
        QJsonArray initialHands, initialDeck;
        if (full) {
            game.first_player_ = pick(playerCount);
            game.final_round_ = pick(2);
            for (auto& player : game.players_) {
                player.passedDevelopment = pick(2);
                QJsonArray row;
                const int handSize = pick(4);
                for (int i = 0; i < handSize; ++i) {
                    EvolutionGame::Card card{nextId++, QStringLiteral("Большой"), {}};
                    player.hand.push_back(card);
                    row.append(card.id);
                }
                initialHands.append(row);
            }
            const int deckSize = pick(20);
            for (int i = 0; i < deckSize; ++i) {
                EvolutionGame::Card card{nextId++, QStringLiteral("Большой"), {}};
                game.deck_.push_back(card);
                initialDeck.append(card.id);
            }
        }
        const int firstPlayer = game.first_player_;
        const bool finalRound = game.final_round_;
        game.finishRound();
        QJsonArray survivors;
        for (const auto& animal : animalIds) {
            bool alive = false;
            for (const auto& player : game.players_)
                for (const auto& candidate : player.animals)
                    alive = alive || candidate.id == animal.first;
            survivors.append(alive);
        }
        QJsonArray remainingPairs;
        for (const int id : pairIds) {
            bool alive = false;
            for (const auto& pair : game.pairs_)
                alive = alive || pair.card.id == id;
            remainingPairs.append(alive);
        }
        QJsonArray scores;
        QJsonArray discarded;
        QJsonArray discardedCards;
        QJsonArray boardCards;
        QJsonArray handsAfter;
        QJsonArray passedAfter;
        for (const auto& player : game.players_) {
            scores.append(player.score);
            discarded.append(static_cast<int>(player.discard.size()));
            QJsonArray discardRow, boardRow;
            for (const auto& card : player.discard)
                discardRow.append(card.id);
            for (const auto& animal : player.animals)
                boardRow.append(animal.card.id);
            discardedCards.append(discardRow);
            boardCards.append(boardRow);
            QJsonArray handRow;
            for (const auto& card : player.hand)
                handRow.append(card.id);
            handsAfter.append(handRow);
            passedAfter.append(player.passedDevelopment);
        }
        QJsonObject result;
        result.insert(QStringLiteral("players"), playerCount);
        result.insert(QStringLiteral("animals"), animals);
        result.insert(QStringLiteral("pairs"), pairs);
        QJsonArray originalPairCards;
        for (const int id : pairIds)
            originalPairCards.append(id);
        result.insert(QStringLiteral("pair_cards"), originalPairCards);
        result.insert(QStringLiteral("survivors"), survivors);
        result.insert(QStringLiteral("remaining_pairs"), remainingPairs);
        result.insert(QStringLiteral("scores"), scores);
        result.insert(QStringLiteral("discarded"), discarded);
        result.insert(QStringLiteral("discarded_cards"), discardedCards);
        result.insert(QStringLiteral("board_cards"), boardCards);
        result.insert(QStringLiteral("initial_hands"), initialHands);
        result.insert(QStringLiteral("initial_deck"), initialDeck);
        result.insert(QStringLiteral("first_player"), firstPlayer);
        result.insert(QStringLiteral("final_round"), finalRound);
        result.insert(QStringLiteral("hands_after"), handsAfter);
        result.insert(QStringLiteral("passed_after"), passedAfter);
        result.insert(QStringLiteral("deck_count_after"), static_cast<int>(game.deck_.size()));
        result.insert(QStringLiteral("finished"), game.game_finished_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

int runOracle(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "--human-advance")
        EvolutionSimulator::verifyHumanAdvance();
    else if (argc > 1 && std::string(argv[1]) == "--combat-matches")
        EvolutionSimulator::generateCombatMatches(10, false);
    else if (argc > 1 && std::string(argv[1]) == "--human-combat-matches")
        EvolutionSimulator::generateCombatMatches(10, true);
    else if (argc > 1 && std::string(argv[1]) == "--poison-matches")
        EvolutionSimulator::generateCombatMatches(10, true, true);
    else if (argc > 1 && std::string(argv[1]) == "--tail-matches")
        EvolutionSimulator::generateCombatMatches(10, true, false, true);
    else if (argc > 1 && std::string(argv[1]) == "--pair-matches")
        EvolutionSimulator::generatePairMatches(10, QStringLiteral("Сотрудничество"));
    else if (argc > 1 && std::string(argv[1]) == "--interaction-matches")
        EvolutionSimulator::generatePairMatches(10, QStringLiteral("Взаимодействие"));
    else if (argc > 1 && std::string(argv[1]) == "--symbiosis-matches")
        EvolutionSimulator::generatePairMatches(10, QStringLiteral("Симбиоз"));
    else if (argc > 1 && std::string(argv[1]) == "--piracy-matches")
        EvolutionSimulator::generatePiracyMatches(10);
    else if (argc > 1 && std::string(argv[1]) == "--mimic-matches")
        EvolutionSimulator::generateMimicMatches(10);
    else if (argc > 1 && std::string(argv[1]) == "--multi-round-matches")
        EvolutionSimulator::generateMultiRoundMatches(10);
    else if (argc > 1 && std::string(argv[1]) == "--simple-matches")
        EvolutionSimulator::generateSimpleMatches(10);
    else if (argc > 1 && std::string(argv[1]) == "--full-round")
        EvolutionSimulator::generate(1000, true);
    else if (argc > 1 && std::string(argv[1]) == "--feeding-start")
        EvolutionSimulator::generateFeedingStart(1000);
    else if (argc > 1 && std::string(argv[1]) == "--piracy")
        EvolutionSimulator::generatePiracy(1000);
    else if (argc > 1 && std::string(argv[1]) == "--activate")
        EvolutionSimulator::generateActivate(1000);
    else if (argc > 1 && std::string(argv[1]) == "--pairs")
        EvolutionSimulator::generatePairOptions(1000);
    else if (argc > 1 && std::string(argv[1]) == "--food")
        EvolutionSimulator::generateFood(1000);
    else if (argc > 1 && std::string(argv[1]) == "--next-round")
        EvolutionSimulator::generateNextRounds(1000);
    else if (argc > 1 && std::string(argv[1]) == "--catalog")
        EvolutionSimulator::generateCatalog();
    else if (argc > 1 && std::string(argv[1]) == "--development")
        EvolutionSimulator::generateDevelopment(1000);
    else if (argc > 1 && std::string(argv[1]) == "--deal")
        EvolutionSimulator::generateDeal(1000);
    else if (argc > 1 && std::string(argv[1]) == "--turns")
        EvolutionSimulator::generateTurns(1000);
    else
        EvolutionSimulator::generate(1000);
    return 0;
}

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    try {
        return runOracle(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
