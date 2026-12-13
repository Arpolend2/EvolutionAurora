#include "../EvolutionGame.h"
#include "../EvolutionBot.h"

#include <QCoreApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <array>
#include <iostream>
#include <random>
#include <vector>

class EvolutionSimulator
{
public:
    static void generate(int count);
    static void generateFast(int count);
    static void generateMimic(int count);
    static void generateAttack(int count);
    static void generateEaten(int count);
};

void EvolutionSimulator::generateEaten(int count)
{
    std::mt19937 rng(55673);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    const std::array<QString, 5> names = {{QStringLiteral("Ядовитое"), QStringLiteral("Падальщик"),
        QStringLiteral("Жировой запас"), QStringLiteral("Паразит"), QStringLiteral("Большой")}};
    const std::array<int, 5> traitIds = {{14, 7, 19, 4, 2}};
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        const int players = 2 + pick(3);
        game.players_.resize(static_cast<std::size_t>(players));
        game.phase_ = QStringLiteral("feeding");
        game.round_ = 3;
        game.feeding_turn_ = 4;
        game.food_supply_ = pick(4);
        int nextId = 1;
        QJsonArray initial, initialPairs;
        std::vector<std::vector<int>> boardIds(static_cast<std::size_t>(players));
        for (int player = 0; player < players; ++player) {
            const int countAnimals = 1 + pick(3);
            for (int slot = 0; slot < countAnimals; ++slot) {
                EvolutionGame::Animal animal;
                animal.id = nextId++;
                animal.card.id = nextId++;
                animal.food = pick(3);
                animal.poisoned = pick(3) == 0;
                QJsonArray traits, traitCards, stored;
                for (std::size_t t = 0; t < names.size(); ++t) {
                    if (pick(3) != 0)
                        continue;
                    EvolutionGame::AppliedTrait trait;
                    trait.card = {nextId++, names[t], {}};
                    trait.fatStored = traitIds[t] == 19 && pick(2);
                    animal.traits.push_back(trait);
                    traits.append(traitIds[t]);
                    traitCards.append(trait.card.id);
                    stored.append(trait.fatStored);
                }
                QJsonObject data;
                data.insert(QStringLiteral("owner"), player);
                data.insert(QStringLiteral("id"), animal.id);
                data.insert(QStringLiteral("card"), animal.card.id);
                data.insert(QStringLiteral("food"), animal.food);
                data.insert(QStringLiteral("poisoned"), animal.poisoned);
                data.insert(QStringLiteral("traits"), traits);
                data.insert(QStringLiteral("traitCards"), traitCards);
                data.insert(QStringLiteral("stored"), stored);
                initial.append(data);
                boardIds[static_cast<std::size_t>(player)].push_back(animal.id);
                game.players_[static_cast<std::size_t>(player)].animals.push_back(animal);
            }
        }
        for (int player = 0; player < players; ++player) {
            const auto& ids = boardIds[static_cast<std::size_t>(player)];
            for (std::size_t slot = 0; slot + 1 < ids.size(); ++slot) {
                if (!pick(2))
                    continue;
                EvolutionGame::PairTrait pair;
                const int type = pick(3);
                pair.card = {nextId++, type == 0 ? QStringLiteral("Сотрудничество") :
                    type == 1 ? QStringLiteral("Взаимодействие") : QStringLiteral("Симбиоз"), {}};
                pair.firstId = ids[slot];
                pair.secondId = ids[slot + 1];
                game.pairs_.push_back(pair);
                QJsonArray data;
                data.append(pair.firstId);
                data.append(pair.secondId);
                data.append(pair.card.id);
                data.append(pair.lastUsedTurn);
                data.append(type == 0 ? 3 : type == 1 ? 11 : 8);
                initialPairs.append(data);
            }
        }
        const int attackerOwner = pick(players);
        const int targetOwner = (attackerOwner + 1 + pick(players - 1)) % players;
        const auto& attackerBoard = boardIds[static_cast<std::size_t>(attackerOwner)];
        const auto& targetBoard = boardIds[static_cast<std::size_t>(targetOwner)];
        const int attacker = attackerBoard[static_cast<std::size_t>(pick(static_cast<int>(attackerBoard.size())))];
        const int target = targetBoard[static_cast<std::size_t>(pick(static_cast<int>(targetBoard.size())))];
        game.active_player_ = attackerOwner;
        game.defense_attacker_ = attacker;
        game.defense_target_ = target;
        game.feeding_action_done_ = pick(2);
        game.feeding_turn_changed_ = pick(2);
        const bool done = game.feeding_action_done_;
        const bool changed = game.feeding_turn_changed_;
        const int supply = game.food_supply_;
        const auto initialPlayers = game.players_;
        const auto initialPairState = game.pairs_;
        std::vector<std::array<int, 3>> tailChoices;
        const auto& targetAnimals = game.players_[static_cast<std::size_t>(targetOwner)].animals;
        for (const auto& animal : targetAnimals) {
            if (animal.id != target)
                continue;
            for (std::size_t slot = 0; slot < animal.traits.size(); ++slot)
                tailChoices.push_back({2, static_cast<int>(slot), animal.traits[slot].card.id});
        }
        for (std::size_t slot = 0; slot < game.pairs_.size(); ++slot) {
            const auto& pair = game.pairs_[slot];
            if (pair.firstId == target || pair.secondId == target)
                tailChoices.push_back({3, static_cast<int>(slot), pair.card.id});
        }
        QJsonObject tailResult;
        tailResult.insert(QStringLiteral("available"), !tailChoices.empty());
        if (!tailChoices.empty()) {
            const auto choice = tailChoices[static_cast<std::size_t>(pick(static_cast<int>(tailChoices.size())))];
            game.finishAttack(false, choice[2]);
            QJsonArray tailAnimals, tailPairs, tailDiscards;
            for (int owner = 0; owner < players; ++owner) {
                QJsonArray discarded;
                for (const auto& card : game.players_[static_cast<std::size_t>(owner)].discard)
                    discarded.append(card.id);
                tailDiscards.append(discarded);
                for (const auto& animal : game.players_[static_cast<std::size_t>(owner)].animals) {
                    QJsonObject row;
                    row.insert(QStringLiteral("owner"), owner);
                    row.insert(QStringLiteral("id"), animal.id);
                    row.insert(QStringLiteral("food"), animal.food);
                    row.insert(QStringLiteral("light"), animal.lightFood);
                    QJsonArray cards, stored;
                    for (const auto& trait : animal.traits) {
                        cards.append(trait.card.id);
                        stored.append(trait.fatStored);
                    }
                    row.insert(QStringLiteral("traitCards"), cards);
                    row.insert(QStringLiteral("stored"), stored);
                    tailAnimals.append(row);
                }
            }
            for (const auto& pair : game.pairs_) {
                QJsonArray row;
                row.append(pair.card.id);
                row.append(pair.lastUsedTurn);
                tailPairs.append(row);
            }
            tailResult.insert(QStringLiteral("kind"), choice[0]);
            tailResult.insert(QStringLiteral("slot"), choice[1]);
            tailResult.insert(QStringLiteral("animals"), tailAnimals);
            tailResult.insert(QStringLiteral("pairs"), tailPairs);
            tailResult.insert(QStringLiteral("discards"), tailDiscards);
            tailResult.insert(QStringLiteral("supply"), game.food_supply_);
            tailResult.insert(QStringLiteral("done"), game.feeding_action_done_);
            tailResult.insert(QStringLiteral("changed"), game.feeding_turn_changed_);
            game.players_ = initialPlayers;
            game.pairs_ = initialPairState;
            game.food_events_.clear();
            game.food_supply_ = supply;
            game.feeding_action_done_ = done;
            game.feeding_turn_changed_ = changed;
            game.defense_attacker_ = attacker;
            game.defense_target_ = target;
        }
        game.finishAttack(true);
        QJsonArray afterAnimals, afterPairs, discards;
        for (int owner = 0; owner < players; ++owner) {
            QJsonArray discarded;
            for (const auto& card : game.players_[static_cast<std::size_t>(owner)].discard)
                discarded.append(card.id);
            discards.append(discarded);
            for (const auto& animal : game.players_[static_cast<std::size_t>(owner)].animals) {
                QJsonArray row;
                row.append(owner);
                row.append(animal.id);
                row.append(animal.card.id);
                row.append(animal.poisoned);
                row.append(animal.food);
                row.append(animal.lightFood);
                QJsonArray stored;
                for (const auto& trait : animal.traits)
                    stored.append(trait.fatStored);
                row.append(stored);
                afterAnimals.append(row);
            }
        }
        for (const auto& pair : game.pairs_) {
            QJsonArray row;
            row.append(pair.firstId);
            row.append(pair.secondId);
            row.append(pair.card.id);
            row.append(pair.lastUsedTurn);
            row.append(pair.name() == QStringLiteral("Сотрудничество") ? 3 :
                       pair.name() == QStringLiteral("Взаимодействие") ? 11 : 8);
            afterPairs.append(row);
        }
        QJsonObject result;
        result.insert(QStringLiteral("players"), players);
        result.insert(QStringLiteral("animals"), initial);
        result.insert(QStringLiteral("pairs"), initialPairs);
        result.insert(QStringLiteral("attacker"), attacker);
        result.insert(QStringLiteral("target"), target);
        result.insert(QStringLiteral("tail"), tailResult);
        result.insert(QStringLiteral("done"), done);
        result.insert(QStringLiteral("changed"), changed);
        result.insert(QStringLiteral("supply"), supply);
        result.insert(QStringLiteral("afterSupply"), game.food_supply_);
        result.insert(QStringLiteral("afterDone"), game.feeding_action_done_);
        result.insert(QStringLiteral("afterChanged"), game.feeding_turn_changed_);
        result.insert(QStringLiteral("afterEvents"), static_cast<int>(game.food_events_.size()));
        result.insert(QStringLiteral("afterAnimals"), afterAnimals);
        result.insert(QStringLiteral("afterPairs"), afterPairs);
        result.insert(QStringLiteral("discards"), discards);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateAttack(int count)
{
    std::mt19937 rng(22831);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.active_player_ = 0;
        game.phase_ = QStringLiteral("feeding");
        game.feeding_action_done_ = pick(2);
        game.defense_fast_used_ = pick(2);
        game.defense_original_fast_used_ = pick(2);
        game.defense_redirected_ = pick(2);
        EvolutionGame::Animal attacker, target;
        attacker.id = 1;
        target.id = 2;
        attacker.food = pick(4);
        attacker.sleeping = pick(4) == 0;
        attacker.predatorUsed = pick(2);
        const bool predator = pick(2);
        if (predator) {
            EvolutionGame::AppliedTrait trait;
            trait.card = {11, QStringLiteral("Хищник"), {}};
            attacker.traits.push_back(trait);
        }
        EvolutionGame::AppliedTrait fast;
        fast.card = {12, QStringLiteral("Быстрое"), {}};
        target.traits.push_back(fast);
        game.players_[0].animals.push_back(attacker);
        game.players_[1].animals.push_back(target);
        const int from = pick(3), to = pick(3);
        QJsonObject result;
        result.insert(QStringLiteral("from"), from);
        result.insert(QStringLiteral("to"), to);
        result.insert(QStringLiteral("food"), attacker.food);
        result.insert(QStringLiteral("sleeping"), attacker.sleeping);
        result.insert(QStringLiteral("used"), attacker.predatorUsed);
        result.insert(QStringLiteral("predator"), predator);
        result.insert(QStringLiteral("done"), game.feeding_action_done_);
        result.insert(QStringLiteral("fast"), game.defense_fast_used_);
        result.insert(QStringLiteral("originalFast"), game.defense_original_fast_used_);
        result.insert(QStringLiteral("redirected"), game.defense_redirected_);
        const bool success = game.attackAnimal(from + 1, to + 1);
        result.insert(QStringLiteral("success"), success);
        result.insert(QStringLiteral("afterUsed"), game.players_[0].animals[0].predatorUsed);
        result.insert(QStringLiteral("afterAttacker"), game.defense_attacker_ < 0 ? -1 : game.defense_attacker_ - 1);
        result.insert(QStringLiteral("afterTarget"), game.defense_target_ < 0 ? -1 : game.defense_target_ - 1);
        result.insert(QStringLiteral("afterOriginal"), game.defense_original_target_ < 0 ? -1 : game.defense_original_target_ - 1);
        result.insert(QStringLiteral("afterFast"), game.defense_fast_used_);
        result.insert(QStringLiteral("afterOriginalFast"), game.defense_original_fast_used_);
        result.insert(QStringLiteral("afterRedirected"), game.defense_redirected_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateMimic(int count)
{
    std::mt19937 rng(39201);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.active_player_ = 0;
        game.phase_ = QStringLiteral("feeding");
        game.round_ = 3;
        game.defense_redirected_ = pick(2);
        game.defense_fast_used_ = pick(2);
        EvolutionGame::Animal attacker, target, alternative;
        attacker.id = 1;
        target.id = 2;
        alternative.id = 3;
        EvolutionGame::AppliedTrait mimic, tail;
        mimic.card = {11, QStringLiteral("Мимикрия"), {}};
        mimic.lastUsedRound = pick(2) ? 3 : 2;
        tail.card = {12, QStringLiteral("Отбрасывание хвоста"), {}};
        target.traits.push_back(mimic);
        alternative.traits.push_back(tail);
        game.players_[0].animals.push_back(attacker);
        game.players_[1].animals.push_back(target);
        game.players_[1].animals.push_back(alternative);
        game.defense_attacker_ = 1;
        game.defense_target_ = 2;
        game.defense_original_target_ = 2;
        const int choice = 1 + pick(4);
        bool legal = false;
        for (const auto& action : EvolutionBot::defenseActions(game))
            legal = legal || (action.kind == evolution_bot::Mimic && action.second == choice);
        QJsonObject result;
        result.insert(QStringLiteral("target"), 1);
        result.insert(QStringLiteral("choice"), choice - 1);
        result.insert(QStringLiteral("fast"), game.defense_fast_used_);
        result.insert(QStringLiteral("redirected"), game.defense_redirected_);
        result.insert(QStringLiteral("last"), mimic.lastUsedRound);
        result.insert(QStringLiteral("legal"), legal);
        const bool success = game.resolveDefense(QStringLiteral("mimic"), choice);
        result.insert(QStringLiteral("success"), success);
        result.insert(QStringLiteral("afterTarget"), game.defense_target_ - 1);
        result.insert(QStringLiteral("afterFast"), game.defense_fast_used_);
        result.insert(QStringLiteral("afterRedirected"), game.defense_redirected_);
        result.insert(QStringLiteral("afterLast"), game.players_[1].animals[0].traits[0].lastUsedRound);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generateFast(int count)
{
    std::mt19937 rng(83156);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.active_player_ = 0;
        game.phase_ = QStringLiteral("feeding");
        game.round_ = 3;
        game.defense_redirected_ = pick(2);
        game.defense_fast_used_ = false;
        game.defense_original_fast_used_ = game.defense_redirected_ && pick(2);
        game.feeding_action_done_ = pick(2);
        game.feeding_turn_changed_ = pick(2);
        EvolutionGame::Animal attacker, original, redirected;
        attacker.id = 1;
        original.id = 2;
        redirected.id = 3;
        auto addTrait = [](EvolutionGame::Animal& animal, int id, const QString& name) {
            EvolutionGame::AppliedTrait trait;
            trait.card = {id, name, {}};
            animal.traits.push_back(trait);
        };
        addTrait(original, 11, QStringLiteral("Быстрое"));
        addTrait(original, 12, QStringLiteral("Отбрасывание хвоста"));
        addTrait(redirected, 13, QStringLiteral("Быстрое"));
        addTrait(redirected, 14, QStringLiteral("Отбрасывание хвоста"));
        game.players_[0].animals.push_back(attacker);
        game.players_[1].animals.push_back(original);
        game.players_[1].animals.push_back(redirected);
        game.defense_attacker_ = 1;
        game.defense_original_target_ = 2;
        game.defense_target_ = game.defense_redirected_ ? 3 : 2;
        QJsonObject result;
        result.insert(QStringLiteral("attacker"), game.defense_attacker_);
        result.insert(QStringLiteral("target"), game.defense_target_);
        result.insert(QStringLiteral("original"), game.defense_original_target_);
        result.insert(QStringLiteral("fast"), game.defense_fast_used_);
        result.insert(QStringLiteral("originalFast"), game.defense_original_fast_used_);
        result.insert(QStringLiteral("redirected"), game.defense_redirected_);
        result.insert(QStringLiteral("done"), game.feeding_action_done_);
        result.insert(QStringLiteral("changed"), game.feeding_turn_changed_);
        const bool success = game.resolveDefense(QStringLiteral("fast"));
        const QString rollText = game.testLog_.last().section(QLatin1Char(' '), -1).remove(QLatin1Char('.'));
        result.insert(QStringLiteral("roll"), rollText.toInt());
        result.insert(QStringLiteral("success"), success);
        result.insert(QStringLiteral("afterAttacker"), game.defense_attacker_);
        result.insert(QStringLiteral("afterTarget"), game.defense_target_);
        result.insert(QStringLiteral("afterFast"), game.defense_fast_used_);
        result.insert(QStringLiteral("afterOriginalFast"), game.defense_original_fast_used_);
        result.insert(QStringLiteral("afterDone"), game.feeding_action_done_);
        result.insert(QStringLiteral("afterChanged"), game.feeding_turn_changed_);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

void EvolutionSimulator::generate(int count)
{
    const std::array<QString, 9> names = {{
        QStringLiteral("Водоплавающее"), QStringLiteral("Большой"),
        QStringLiteral("Быстрое"), QStringLiteral("Мимикрия"),
        QStringLiteral("Падальщик"), QStringLiteral("Отбрасывание хвоста"),
        QStringLiteral("Норное"), QStringLiteral("Камуфляж"), QStringLiteral("Острое зрение")
    }};
    const std::array<int, 9> ids = {{1, 2, 5, 6, 7, 10, 15, 16, 17}};
    std::mt19937 rng(81624);
    auto pick = [&rng](int limit) { return static_cast<int>(rng() % static_cast<unsigned>(limit)); };
    for (int iteration = 0; iteration < count; ++iteration) {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.round_ = 3;
        game.phase_ = QStringLiteral("feeding");
        game.defense_fast_used_ = pick(2) != 0;
        game.defense_redirected_ = pick(2) != 0;
        const bool mimicUsed = pick(2) != 0;
        QJsonArray animals;
        std::vector<int> animalIds;
        std::vector<std::vector<int>> traitCardIds;
        int nextId = 1;
        for (int owner = 0; owner < 2; ++owner) {
            const int animalCount = 1 + pick(4);
            for (int a = 0; a < animalCount; ++a) {
                EvolutionGame::Animal animal;
                animal.id = nextId++;
                animal.food = pick(4);
                animal.sleeping = pick(5) == 0;
                QJsonArray traitIds;
                std::vector<int> cardIds;
                for (std::size_t t = 0; t < names.size(); ++t) {
                    if (pick(3) != 0)
                        continue;
                    EvolutionGame::AppliedTrait trait;
                    trait.card.id = nextId++;
                    trait.card.trait = names[t];
                    if (ids[t] == 6 && mimicUsed)
                        trait.lastUsedRound = game.round_;
                    animal.traits.push_back(trait);
                    traitIds.append(ids[t]);
                    cardIds.push_back(trait.card.id);
                }
                QJsonObject entry;
                entry.insert(QStringLiteral("owner"), owner);
                entry.insert(QStringLiteral("fed"), game.isFed(animal));
                entry.insert(QStringLiteral("traits"), traitIds);
                animals.append(entry);
                animalIds.push_back(animal.id);
                traitCardIds.push_back(cardIds);
                game.players_[static_cast<std::size_t>(owner)].animals.push_back(animal);
            }
        }
        const int target = 0;
        const int attacker = static_cast<int>(game.players_[0].animals.size());
        game.defense_target_ = animalIds[static_cast<std::size_t>(target)];
        game.defense_attacker_ = animalIds[static_cast<std::size_t>(attacker)];
        QJsonArray pairs;
        std::vector<int> pairIds;
        for (int owner = 0, offset = 0; owner < 2; ++owner) {
            const int size = static_cast<int>(game.players_[static_cast<std::size_t>(owner)].animals.size());
            for (int index = 0; index + 1 < size; ++index) {
                if (pick(2))
                    continue;
                const int first = offset + index;
                const int second = first + 1;
                EvolutionGame::PairTrait pair;
                pair.card.id = nextId++;
                const bool symbiosis = pick(2) != 0;
                pair.card.trait = symbiosis ? QStringLiteral("Симбиоз") : QStringLiteral("Сотрудничество");
                pair.firstId = animalIds[static_cast<std::size_t>(first)];
                pair.secondId = animalIds[static_cast<std::size_t>(second)];
                game.pairs_.push_back(pair);
                pairIds.push_back(pair.card.id);
                QJsonArray edge;
                edge.append(first);
                edge.append(second);
                edge.append(symbiosis ? 8 : 3);
                pairs.append(edge);
            }
            offset += size;
        }
        std::vector<bool> mimic(animalIds.size(), false);
        std::vector<bool> tails(traitCardIds[static_cast<std::size_t>(target)].size(), false);
        std::vector<bool> pairTails(pairIds.size(), false);
        bool fast = false;
        bool accept = false;
        for (const auto& action : EvolutionBot::defenseActions(game)) {
            if (action.kind == evolution_bot::Fast)
                fast = true;
            else if (action.kind == evolution_bot::Accept)
                accept = true;
            else if (action.kind == evolution_bot::Mimic) {
                for (std::size_t i = 0; i < animalIds.size(); ++i)
                    if (action.second == animalIds[i])
                        mimic[i] = true;
            } else if (action.kind == evolution_bot::Tail) {
                for (std::size_t i = 0; i < tails.size(); ++i)
                    if (action.card == traitCardIds[static_cast<std::size_t>(target)][i])
                        tails[i] = true;
                for (std::size_t i = 0; i < pairIds.size(); ++i)
                    if (action.card == pairIds[i])
                        pairTails[i] = true;
            }
        }
        auto jsonBools = [](const std::vector<bool>& values) {
            QJsonArray array;
            for (const bool value : values)
                array.append(value);
            return array;
        };
        QJsonObject result;
        result.insert(QStringLiteral("animals"), animals);
        result.insert(QStringLiteral("pairs"), pairs);
        result.insert(QStringLiteral("attacker"), attacker);
        result.insert(QStringLiteral("target"), target);
        result.insert(QStringLiteral("fast_used"), game.defense_fast_used_);
        result.insert(QStringLiteral("redirected"), game.defense_redirected_);
        result.insert(QStringLiteral("mimic_used"), mimicUsed);
        result.insert(QStringLiteral("fast"), fast);
        result.insert(QStringLiteral("mimic"), jsonBools(mimic));
        result.insert(QStringLiteral("tail_traits"), jsonBools(tails));
        result.insert(QStringLiteral("tail_pairs"), jsonBools(pairTails));
        result.insert(QStringLiteral("accept"), accept);
        std::cout << QJsonDocument(result).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    if (argc > 1 && std::string(argv[1]) == "--eaten-board")
        EvolutionSimulator::generateEaten(1000);
    else if (argc > 1 && std::string(argv[1]) == "--attack-step")
        EvolutionSimulator::generateAttack(1000);
    else if (argc > 1 && std::string(argv[1]) == "--mimic-step")
        EvolutionSimulator::generateMimic(1000);
    else if (argc > 1 && std::string(argv[1]) == "--fast-step")
        EvolutionSimulator::generateFast(1000);
    else
        EvolutionSimulator::generate(1000);
    return 0;
}
