#include <QCoreApplication>
#include <QDataStream>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QObject>
#include <QStringList>
#include <QVariantList>
#include <QVariantMap>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define private public
#define main simulatorMain
#include "simulator.cpp"
#undef main
#undef private

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    for (int scenario = 2; scenario <= 5; ++scenario) {
        const int count = scenario == 5 ? 2 : scenario;
        EvolutionGame game(nullptr, false);
        game.players_.resize(count);
        const int viewer = 1;
        game.active_player_ = viewer;
        game.first_player_ = 0;
        game.round_ = 3;
        game.feeding_turn_ = 2;
        game.food_supply_ = 5;
        game.phase_ = count == 2 ? QStringLiteral("development") : QStringLiteral("feeding");
        game.players_[viewer].hand = {
            {1, QStringLiteral("Хищник"), QStringLiteral("Паразит")},
            {2, QStringLiteral("Симбиоз"), QString()}
        };
        for (int owner = 0; owner < count; ++owner) {
            game.players_[owner].score = owner * 2;
            game.players_[owner].hand.push_back({100 + owner, QStringLiteral("Большой"), QString()});
            EvolutionGame::Animal animal;
            animal.id = 10 + owner;
            animal.food = owner % 2;
            animal.lightFood = animal.food;
            EvolutionGame::AppliedTrait trait;
            trait.card.trait = owner == viewer ? QStringLiteral("Хищник") : QStringLiteral("Быстрое");
            animal.traits.push_back(trait);
            game.players_[owner].animals.push_back(animal);
        }
        EvolutionGame::Animal extra;
        extra.id = 20;
        extra.food = 2;
        EvolutionGame::AppliedTrait fat;
        fat.card.trait = QStringLiteral("Жировой запас");
        fat.fatStored = true;
        extra.traits.push_back(fat);
        EvolutionGame::AppliedTrait pirate;
        pirate.card.trait = QStringLiteral("Пиратство");
        pirate.lastUsedRound = game.round_;
        extra.traits.push_back(pirate);
        game.players_[viewer].animals.push_back(extra);
        EvolutionGame::Animal third;
        third.id = 21;
        third.sleeping = true;
        game.players_[viewer].animals.push_back(third);
        EvolutionGame::PairTrait pair;
        pair.card.trait = QStringLiteral("Симбиоз");
        pair.firstId = 11;
        pair.secondId = 20;
        game.pairs_.push_back(pair);
        pair.card.trait = QStringLiteral("Взаимодействие");
        pair.firstId = 20;
        pair.secondId = 21;
        game.pairs_.push_back(pair);

        std::vector<Action> actions;
        QString phase;
        if (scenario == 5) {
            game.players_[viewer].hand.clear();
            for (auto& player : game.players_)
                player.animals.clear();
            game.pairs_.clear();
            phase = QStringLiteral("development");
            actions = {{DevelopmentPass}};
        } else if (count == 2) {
            phase = QStringLiteral("development");
            actions = {{Animal, 0}, {Trait, 0, 10, -1, 1, 0, QStringLiteral("Паразит")},
                       {Pair, 1, 11, 20, 0, 0, QStringLiteral("Симбиоз")}, {DevelopmentPass}};
        } else if (count == 3) {
            phase = QStringLiteral("feeding");
            actions = {{Feed, -1, 11}, {Attack, -1, 11, 12, 0, 0, QStringLiteral("Хищник")},
                       {Fat, -1, 20, -1, 0, 2, QStringLiteral("Жировой запас")}, {FeedingPass}};
        } else {
            phase = QStringLiteral("defense");
            actions = {{Mimic, -1, 11, 20, 0, 0, QStringLiteral("Мимикрия")},
                       {Tail, 99, 11, 10, 0, 0, QStringLiteral("Быстрое")}, {Accept, -1, 11, 10}};
        }
        std::unordered_map<int, int> animalIndices;
        QJsonObject example;
        example.insert(QStringLiteral("observation"),
                       EvolutionSimulator::structuredObservation(game, viewer, animalIndices, phase));
        QJsonArray options;
        for (const Action& action : actions) {
            QJsonObject option;
            const bool cardAction = action.kind == Animal || action.kind == Trait || action.kind == Pair;
            const auto first = animalIndices.find(action.first);
            const auto second = animalIndices.find(action.second);
            option.insert(QStringLiteral("kind_id"), static_cast<int>(action.kind));
            option.insert(QStringLiteral("trait_id"), traitId(action.trait));
            option.insert(QStringLiteral("card_index"), cardAction ? action.card : -1);
            option.insert(QStringLiteral("first_animal"), first == animalIndices.end() ? -1 : first->second);
            option.insert(QStringLiteral("second_animal"), second == animalIndices.end() ? -1 : second->second);
            option.insert(QStringLiteral("amount"), action.amount / 5.0);
            option.insert(QStringLiteral("property"), action.property);
            option.insert(QStringLiteral("features"), features(game, viewer, action));
            options.append(option);
        }
        example.insert(QStringLiteral("actions"), options);
        const auto scores = EvolutionBot::graphScores(game, viewer, actions);
        if (EvolutionBot::choose(game, viewer, {}) != -1)
            throw std::runtime_error("empty action list must not select an action");
        if (EvolutionBot::choose(game, viewer, actions) !=
            std::max_element(scores.begin(), scores.end()) - scores.begin())
            throw std::runtime_error("graph bot selected the wrong action");
        game.players_[0].hand[0].trait = QStringLiteral("Паразит");
        if (EvolutionBot::graphScores(game, viewer, actions) != scores)
            throw std::runtime_error("hidden opponent card affected graph scores");
        QJsonArray actual;
        for (float score : scores)
            actual.append(score);
        example.insert(QStringLiteral("native_scores"), actual);
        std::cout << QJsonDocument(example).toJson(QJsonDocument::Compact).constData() << '\n';
    }
}
