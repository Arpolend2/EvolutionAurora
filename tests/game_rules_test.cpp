#include <QObject>
#include <QStringList>
#include <QVariantList>
#include <vector>

#define private public
#include "../EvolutionGame.h"
#undef private

#include <QCoreApplication>
#include <QDataStream>
#include <QFile>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QVariantMap>
#include <cstdlib>
#include <iostream>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

EvolutionGame::AppliedTrait trait(int id, const QString& name)
{
    EvolutionGame::AppliedTrait result;
    result.card.id = id;
    result.card.trait = name;
    return result;
}

void setup(EvolutionGame& game)
{
    game.players_.resize(2);
    game.players_[0].name = QStringLiteral("A");
    game.players_[1].name = QStringLiteral("B");
    game.active_player_ = 0;
    game.phase_ = QStringLiteral("feeding");
    game.feeding_turn_ = 1;
    game.food_supply_ = 4;
}

} // namespace

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.players_[0].name = QStringLiteral("Бот");
        game.players_[0].bot = true;
        game.players_[0].hand.push_back({1, QStringLiteral("Быстрое"), QString()});
        game.players_[1].hand.push_back({2, QStringLiteral("Быстрое"), QString()});
        game.active_player_ = 0;
        game.phase_ = QStringLiteral("development");
        std::vector<QVariantMap> events;
        QObject::connect(&game, &EvolutionGame::botAction, &game,
                         [&events](const QVariantMap& event) { events.push_back(event); });
        game.playBotDevelopment();
        require(events.size() == 1 && events[0].value(QStringLiteral("kind")).toString() == QStringLiteral("animal"),
                "bot animal play must emit one visual event");
        require(!events[0].contains(QStringLiteral("card")),
                "face-down bot animal must not reveal the card");
        const QVariantList before = events[0].value(QStringLiteral("beforePlayers")).toList();
        require(before.size() == 2 &&
                before[0].toMap().value(QStringLiteral("animals")).toList().isEmpty() &&
                game.players_[0].animals.size() == 1 && game.active_player_ == 1,
                "bot animation snapshot must precede the action without delaying gameplay");
    }
    {
        EvolutionGame game(nullptr, false);
        game.players_.resize(2);
        game.players_[0].bot = true;
        game.players_[0].hand.push_back({1, QStringLiteral("Быстрое"), QString()});
        game.players_[1].hand.push_back({2, QStringLiteral("Быстрое"), QString()});
        EvolutionGame::Animal animal;
        animal.id = 10;
        game.players_[0].animals.push_back(animal);
        game.active_player_ = 0;
        game.phase_ = QStringLiteral("development");
        QVariantMap event;
        QObject::connect(&game, &EvolutionGame::botAction, &game,
                         [&event](const QVariantMap& value) { event = value; });
        const int newAnimalId = game.next_animal_id_;
        game.playBotDevelopment();
        const QString kind = event.value(QStringLiteral("kind")).toString();
        if (kind == QStringLiteral("trait"))
            require(event.value(QStringLiteral("target")).toInt() == 10 &&
                    event.value(QStringLiteral("card")).toMap().value(QStringLiteral("trait")).toString() ==
                        QStringLiteral("Быстрое") &&
                    game.players_[0].animals[0].traits.size() == 1,
                    "bot trait event must identify the played card and target");
        else if (kind == QStringLiteral("animal"))
            require(event.value(QStringLiteral("target")).toInt() == newAnimalId &&
                    game.players_[0].animals.size() == 2,
                    "bot animal event must identify the new animal");
        else
            require(event.isEmpty() && game.players_[0].passedDevelopment,
                    "bot development pass must not emit a card event");
        const QVariantList before = event.value(QStringLiteral("beforePlayers")).toList();
        require(before[0].toMap().value(QStringLiteral("animals")).toList()[0].toMap()
                    .value(QStringLiteral("traits")).toList().isEmpty(),
                "bot trait snapshot must precede placement");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.phase_ = QStringLiteral("development");
        game.players_[0].bot = true;
        game.heuristic_bots_ = true;
        game.players_[0].hand = {{1, QStringLiteral("Сотрудничество"), QString()}};
        game.players_[1].hand = {{2, QStringLiteral("Быстрое"), QString()}};
        EvolutionGame::Animal first, second;
        first.id = 10;
        second.id = 11;
        game.players_[0].animals = {first, second};
        QVariantMap event;
        QObject::connect(&game, &EvolutionGame::botAction, &game,
                         [&event](const QVariantMap& value) { event = value; });
        game.playBotDevelopment();
        const QVariantList before = event.value(QStringLiteral("beforePlayers")).toList();
        require(event.value(QStringLiteral("kind")).toString() == QStringLiteral("pair") &&
                event.value(QStringLiteral("target")).toInt() == 10 &&
                event.value(QStringLiteral("second")).toInt() == 11 &&
                before[0].toMap().value(QStringLiteral("pairs")).toList().isEmpty() &&
                game.pairs_.size() == 1,
                "bot pair event must identify both animals and precede the placement");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.players_[0].bot = true;
        game.bot_acting_ = true;
        EvolutionGame::Animal animal;
        animal.id = 10;
        game.players_[0].animals.push_back(animal);
        QVariantMap event;
        QObject::connect(&game, &EvolutionGame::botAction, &game,
                         [&event](const QVariantMap& value) { event = value; });
        game.feedAnimal(10);
        require(event.value(QStringLiteral("kind")).toString() == QStringLiteral("food") &&
                event.value(QStringLiteral("target")).toInt() == 10 &&
                event.value(QStringLiteral("light")).toBool() &&
                event.value(QStringLiteral("fromSupply")).toBool(),
                "bot feeding must emit a light food placement event");
        const QVariantList before = event.value(QStringLiteral("beforePlayers")).toList();
        require(before[0].toMap().value(QStringLiteral("animals")).toList()[0].toMap()
                    .value(QStringLiteral("food")).toInt() == 0 &&
                game.players_[0].animals[0].food == 1,
                "bot food snapshot must precede feeding");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.players_[0].bot = true;
        game.bot_acting_ = true;
        game.round_ = 1;
        EvolutionGame::Animal pirate, victim;
        pirate.id = 10;
        pirate.traits = {trait(1, QStringLiteral("Пиратство"))};
        victim.id = 20;
        victim.traits = {trait(2, QStringLiteral("Большой"))};
        victim.food = victim.lightFood = 1;
        game.players_[0].animals = {pirate};
        game.players_[1].animals = {victim};
        QVariantMap event;
        QObject::connect(&game, &EvolutionGame::botAction, &game,
                         [&event](const QVariantMap& value) { event = value; });
        require(game.stealFood(10, 20, true), "bot pirate must be able to steal food");
        const QVariantList before = event.value(QStringLiteral("beforePlayers")).toList();
        require(event.value(QStringLiteral("source")).toInt() == 20 &&
                event.value(QStringLiteral("target")).toInt() == 10 &&
                before[1].toMap().value(QStringLiteral("animals")).toList()[0].toMap()
                    .value(QStringLiteral("food")).toInt() == 1 &&
                game.players_[1].animals[0].food == 0,
                "piracy animation must begin before food leaves its source");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.players_[0].bot = true;
        game.bot_acting_ = true;
        EvolutionGame::Animal animal;
        animal.id = 10;
        animal.traits = {trait(1, QStringLiteral("Жировой запас"))};
        animal.traits[0].fatStored = true;
        game.players_[0].animals = {animal};
        QVariantMap event;
        QObject::connect(&game, &EvolutionGame::botAction, &game,
                         [&event](const QVariantMap& value) { event = value; });
        require(game.useFat(10, 1), "bot should be able to use stored fat");
        const QVariantList before = event.value(QStringLiteral("beforePlayers")).toList();
        const QVariantMap beforeAnimal = before[0].toMap().value(QStringLiteral("animals")).toList()[0].toMap();
        require(event.value(QStringLiteral("source")).toInt() == 10 &&
                event.value(QStringLiteral("target")).toInt() == 10 &&
                !event.value(QStringLiteral("light")).toBool() &&
                beforeAnimal.value(QStringLiteral("traits")).toList()[0].toMap()
                    .value(QStringLiteral("fatStored")).toBool() &&
                !game.players_[0].animals[0].traits[0].fatStored,
                "fat animation must start with the stored token still visible");
    }
    for (int count = 2; count <= 4; ++count) {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.players_.resize(static_cast<std::size_t>(count));
        EvolutionGame::Animal hungry;
        hungry.id = 1;
        game.players_[0].animals = {hungry};
        game.beginFeeding();
        require(game.phase() == QStringLiteral("roll") && game.foodRoll().isEmpty(),
                "feeding must wait for a dice roll");
        QByteArray beforeRoll;
        QDataStream beforeOut(&beforeRoll, QIODevice::WriteOnly);
        beforeOut.setVersion(QDataStream::Qt_5_6);
        game.writeState(beforeOut);
        EvolutionGame beforeRestored(nullptr, false);
        QDataStream beforeIn(&beforeRoll, QIODevice::ReadOnly);
        beforeIn.setVersion(QDataStream::Qt_5_6);
        require(beforeRestored.readState(beforeIn) && beforeRestored.phase() == QStringLiteral("roll") &&
                beforeRestored.foodRoll().isEmpty() && beforeRestored.rollFood(),
                "an unrolled state must survive a restart and allow rolling");
        require(!game.finishFoodRoll(), "feeding must not start before rolling");
        require(game.rollFood(), "food dice roll should succeed");
        const QString result = game.foodRoll();
        const QStringList values = result.split(QStringLiteral(" + "));
        const int diceCount = count == 2 ? 1 : 2;
        const int modifier = count == 3 ? 0 : 2;
        require(values.size() == diceCount + (modifier ? 1 : 0), "wrong number of food dice");
        int total = modifier;
        for (int i = 0; i < diceCount; ++i) {
            const int die = values[i].toInt();
            require(die >= 1 && die <= 6, "food die must be between one and six");
            total += die;
        }
        require(game.foodSupply() == total, "food supply must match the dice");
        require(!game.rollFood() && game.foodRoll() == result, "dice cannot be rerolled");
        QByteArray snapshot;
        QDataStream out(&snapshot, QIODevice::WriteOnly);
        out.setVersion(QDataStream::Qt_5_6);
        game.writeState(out);
        EvolutionGame restored(nullptr, false);
        QDataStream in(&snapshot, QIODevice::ReadOnly);
        in.setVersion(QDataStream::Qt_5_6);
        require(restored.readState(in) && restored.foodRoll() == result &&
                restored.phase() == QStringLiteral("roll"), "rolled dice must survive a restart");
        require(!restored.rollFood() && restored.finishFoodRoll(), "restored roll must continue without reroll");
        require(restored.phase() == QStringLiteral("transfer"), "first player should receive the feeding turn");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.phase_ = QStringLiteral("development");
        game.players_[0].hand = {{1, QStringLiteral("Большой"), {}}};
        game.players_[1].hand = {{2, QStringLiteral("Большой"), {}}};
        game.playAnimal(0);
        require(game.players_[0].passedDevelopment && game.activePlayer() == 1,
                "empty hand must automatically pass development");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.players_[1].bot = true;
        game.players_[0].hand = {{1, QStringLiteral("Большой"), {}}};
        game.prepareHumanTurn(QStringLiteral("development"));
        require(game.phase() == QStringLiteral("development") && !game.transfer_pending_,
                "one human must not confirm device transfer");
        game.players_[1].bot = false;
        game.prepareHumanTurn(QStringLiteral("development"));
        require(game.phase() == QStringLiteral("transfer") && game.transfer_pending_,
                "multiple humans must still confirm device transfer");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal predator, prey;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник"))};
        prey.id = 2;
        game.players_[0].animals = {predator};
        game.players_[1].animals = {prey};
        game.food_supply_ = 0;
        require(game.hasFeedingAction() && !game.autoPassFeeding(),
                "available predation must prevent automatic pass");
        game.feeding_action_done_ = true;
        require(!game.hasFeedingAction(), "a completed attack must not remain available");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal hungry;
        hungry.id = 1;
        hungry.traits = {trait(2, QStringLiteral("Спячка"))};
        game.round_ = 1;
        game.players_[0].animals = {hungry};
        game.feeding_action_done_ = true;
        require(game.hasFeedingAction() && !game.autoPassFeeding(),
                "available hibernation must prevent automatic pass");
        require(game.activateTrait(1, 2), "hibernation should be available");
        QCoreApplication::processEvents();
        require(game.phase() != QStringLiteral("feeding") || game.activePlayer() != 0,
                "turn must end when no action remains");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal animal;
        animal.id = 1;
        animal.traits = {trait(1, QStringLiteral("Хищник")),
                         trait(2, QStringLiteral("Паразит")),
                         trait(3, QStringLiteral("Большой"))};
        require(game.animalNeed(animal) == 5, "food requirements are incorrect");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal predator;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник"))};
        EvolutionGame::Animal prey;
        prey.id = 2;
        prey.traits = {trait(2, QStringLiteral("Большой"))};
        EvolutionGame::Animal otherPredator;
        otherPredator.id = 3;
        otherPredator.traits = {trait(4, QStringLiteral("Хищник"))};
        game.players_[0].animals.push_back(predator);
        game.players_[1].animals = {prey, otherPredator};
        require(!game.attackAnimal(1, 2), "large prey must be protected");
        require(!game.players_[0].animals[0].predatorUsed, "invalid attack used predator");
        game.players_[1].animals[0].traits = {trait(3, QStringLiteral("Ядовитое"))};
        game.food_supply_ = 0;
        require(game.attackAnimal(1, 2), "legal attack must succeed without food in supply");
        require(game.players_[1].animals.size() == 1 && game.players_[1].animals[0].id == 3,
                "prey survived a successful attack");
        const auto& result = game.players_[0].animals[0];
        require(result.food == 2 && result.lightFood == 0, "attack must give two dark food");
        require(result.predatorUsed && result.poisoned, "attack state is incorrect");
        require(game.phase_ == QStringLiteral("transfer") && game.active_player_ == 1,
                "predator action must end the attacker's turn");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal animal;
        animal.id = 1;
        animal.traits = {trait(1, QStringLiteral("Жировой запас")),
                         trait(2, QStringLiteral("Жировой запас"))};
        game.players_[0].animals.push_back(animal);
        auto& current = game.players_[0].animals[0];
        require(game.addFood(current, true) && game.addFood(current, true) &&
                game.addFood(current, false), "food and fat should be accepted");
        require(current.food == 1 && current.lightFood == 1 &&
                current.traits[0].fatStored && current.traits[1].fatStored,
                "fat should be stored separately from food");
        current.food = 0;
        current.lightFood = 0;
        require(game.activateTrait(1, 1), "fat activation failed");
        require(current.food == 1 && !current.traits[0].fatStored && current.traits[1].fatStored,
                "only required fat should be converted to dark food");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal animal;
        animal.id = 1;
        animal.traits = {trait(1, QStringLiteral("Топотун"))};
        game.players_[0].animals.push_back(animal);
        require(game.activateTrait(1, 1), "grazing activation failed");
        require(game.food_supply_ == 3 && !game.activateTrait(1, 1),
                "grazing must be limited to once per feeding turn");
        ++game.feeding_turn_;
        require(game.activateTrait(1, 1), "grazing should reset on a later turn");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        EvolutionGame::Animal animal;
        animal.id = 1;
        animal.traits = {trait(1, QStringLiteral("Спячка"))};
        game.players_[0].animals.push_back(animal);
        require(game.activateTrait(1, 1), "hibernation should be available");
        require(game.isFed(game.players_[0].animals[0]), "hibernation should feed the animal");
        game.phase_ = QStringLiteral("result");
        game.deck_.push_back({});
        game.nextRound();
        game.phase_ = QStringLiteral("feeding");
        game.transfer_pending_ = false;
        game.active_player_ = 0;
        require(!game.activateTrait(1, 1), "hibernation must not be used in consecutive rounds");
        game.round_ = 3;
        game.final_round_ = true;
        require(!game.activateTrait(1, 1), "hibernation must not be used in the final round");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        EvolutionGame::Animal animal;
        animal.id = 1;
        animal.food = 1;
        game.players_[0].animals.push_back(animal);
        game.players_[0].score = 50;
        game.finishRound();
        require(game.players_[0].score == 2, "scores must not accumulate between rounds");
        require(!game.gameFinished(), "the final round has not yet been played");
        game.nextRound();
        require(game.final_round_, "an empty deck should start the final round");
        game.players_[0].animals[0].food = 1;
        game.finishRound();
        require(game.gameFinished(), "game should finish after the final round");
        game.nextRound();
        require(game.phase() == QStringLiteral("result"), "a finished game must not start another round");
        game.resetGame();
        require(!game.started(), "reset should return to the menu");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.phase_ = QStringLiteral("development");
        auto& bot = game.players_[0];
        bot.bot = true;
        game.heuristic_bots_ = true;
        game.players_[1].hand = {{99, QStringLiteral("Большой"), {}}};
        bot.hand = {{1, QStringLiteral("Паразит"), {}},
                    {2, QStringLiteral("Большой"), {}}};
        game.playBotDevelopment();
        require(bot.animals.size() == 1 && bot.animals[0].traits.empty(),
                "bot must not attach parasite to its own animal");
        require(bot.hand.size() == 1 && !bot.passedDevelopment,
                "bot should continue development after playing a card");
        game.phase_ = QStringLiteral("development");
        game.transfer_pending_ = false;
        game.active_player_ = 0;
        game.playBotDevelopment();
        require(bot.animals[0].traits.size() == 1 && bot.hand.empty(),
                "bot should play another card on its next turn");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.phase_ = QStringLiteral("development");
        auto& bot = game.players_[0];
        bot.bot = true;
        game.heuristic_bots_ = true;
        EvolutionGame::Animal animal;
        animal.id = 1;
        bot.animals = {animal};
        bot.hand = {{1, QStringLiteral("Паразит"), QStringLiteral("Хищник")}};
        game.playBotDevelopment();
        require(game.hasTrait(bot.animals[0], QStringLiteral("Хищник")) && bot.hand.empty(),
                "bot must be able to play the other side of a card");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.first_player_ = 1;
        game.deck_ = {{1, QStringLiteral("Большой"), {}},
                      {2, QStringLiteral("Норное"), {}},
                      {3, QStringLiteral("Быстрое"), {}}};
        game.finishRound();
        require(game.players_[0].hand.size() == 1 && game.players_[1].hand.size() == 2,
                "remaining cards must be dealt one at a time starting with the first player");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        EvolutionGame::Animal pirate;
        pirate.id = 1;
        pirate.traits = {trait(1, QStringLiteral("Пиратство"))};
        EvolutionGame::Animal victim;
        victim.id = 2;
        victim.traits = {trait(2, QStringLiteral("Большой"))};
        victim.food = 1;
        victim.lightFood = 1;
        game.players_[0].animals.push_back(pirate);
        game.players_[1].animals.push_back(victim);
        require(game.canActivateTrait(game.players_[0].animals[0],
                game.players_[0].animals[0].traits[0], 0), "piracy should be available");
        require(!game.stealFood(1, 2, false), "cannot steal a nonexistent dark token");
        require(game.stealFood(1, 2, true), "pirate should take a light token");
        require(game.players_[0].animals[0].lightFood == 1 &&
                game.players_[1].animals[0].food == 0, "stolen token must retain its color");
        require(game.phase_ == QStringLiteral("feeding"), "piracy does not end the feeding turn");
        require(!game.stealFood(1, 2, true), "piracy is limited to once per round");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        EvolutionGame::Animal pirate, victim;
        pirate.id = 1;
        pirate.food = 1;
        pirate.traits = {trait(1, QStringLiteral("Пиратство")), trait(2, QStringLiteral("Жировой запас"))};
        victim.id = 2;
        victim.food = victim.lightFood = 1;
        victim.traits = {trait(3, QStringLiteral("Большой"))};
        game.players_[0].animals = {pirate};
        game.players_[1].animals = {victim};
        require(game.stealFood(1, 2, true), "fed pirate should be able to fill an empty fat reserve");
        require(game.players_[0].animals[0].traits[1].fatStored, "stolen food should fill fat");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal animal;
        animal.sleeping = true;
        animal.traits = {trait(1, QStringLiteral("Жировой запас"))};
        require(!game.canReceiveFood(animal), "hibernating animals cannot receive food or fill fat");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal a, b, c;
        a.id = 1; b.id = 2; c.id = 3;
        game.players_[0].animals = {a, b, c};
        game.phase_ = QStringLiteral("development");
        game.players_[0].hand = {{10, QStringLiteral("Симбиоз"), {}}};
        require(!game.playPairTrait(0, 1, 3, 0), "non-neighboring animals cannot be paired");
        require(game.pairs_.empty() && game.players_[0].hand.size() == 1,
                "rejected pair must not consume the card");
        require(game.playPairTrait(0, 2, 1, 0), "adjacent animals may be paired in either order");
        game.phase_ = QStringLiteral("development");
        game.transfer_pending_ = false;
        game.active_player_ = 0;
        game.players_[0].hand = {{11, QStringLiteral("Сотрудничество"), {}}};
        require(!game.playPairTrait(0, 1, 2, 0), "different pair traits cannot share one pair");
        require(game.pairs_.size() == 1 && game.players_[0].hand.size() == 1,
                "occupied pair must not consume the card");
        require(game.playPairTrait(0, 2, 3, 0), "another neighboring pair may be used");
        require(game.pairs_.size() == 2, "one animal may be paired with each neighbor");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal a, b, c;
        a.id = 1; b.id = 2; c.id = 3;
        game.players_[0].animals = {a, b, c};
        game.players_[0].bot = true;
        game.players_[1].hand = {{99, QStringLiteral("Большой"), {}}};
        game.phase_ = QStringLiteral("development");
        game.pairs_ = {{{10, QStringLiteral("Симбиоз"), {}}, 0, 1, 2}};
        game.players_[0].hand = {{11, QStringLiteral("Сотрудничество"), {}}};
        game.playBotDevelopment();
        require(game.pairs_.size() == 1 ||
                    (game.pairs_.size() == 2 && game.pairs_[1].firstId == 2 && game.pairs_[1].secondId == 3),
                "bot must choose an unoccupied neighboring pair");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal a, b, c;
        a.id = 1; b.id = 2; c.id = 3;
        game.players_[0].animals = {a, b, c};
        game.players_[0].bot = true;
        game.players_[1].hand = {{99, QStringLiteral("Большой"), {}}};
        game.phase_ = QStringLiteral("development");
        game.pairs_ = {{{10, QStringLiteral("Симбиоз"), {}}, 0, 1, 2},
                       {{11, QStringLiteral("Взаимодействие"), {}}, 0, 2, 3}};
        game.players_[0].hand = {{12, QStringLiteral("Сотрудничество"), {}}};
        game.next_animal_id_ = 4;
        game.playBotDevelopment();
        require(game.pairs_.size() == 2,
                "bot must not pair non-neighbors or use an occupied pair");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal first;
        first.id = 1;
        EvolutionGame::Animal second;
        second.id = 2;
        game.players_[0].animals = {first, second};
        game.phase_ = QStringLiteral("development");
        game.players_[0].hand = {{1, QStringLiteral("Симбиоз"), {}}};
        require(game.playPairTrait(0, 1, 2, 0), "pair should be played on two animals");
        require(game.pairs_.size() == 1, "pair should be stored once");
        require(!game.canReceiveFood(game.players_[0].animals[1]), "protected animal must wait for symbiont");
        game.phase_ = QStringLiteral("feeding");
        game.transfer_pending_ = false;
        game.active_player_ = 0;
        require(game.giveFood(1, true, true), "symbiont should receive food");
        require(game.canReceiveFood(game.players_[0].animals[1]), "fed symbiont should unlock feeding");
        EvolutionGame::Animal predator;
        require(!game.canAttackTarget(predator, game.players_[0].animals[1]),
                "living symbiont must protect its partner");
        game.removePairsForAnimal(1);
        require(game.canAttackTarget(predator, game.players_[0].animals[1]),
                "removing symbiont must remove protection");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal a;
        EvolutionGame::Animal b;
        EvolutionGame::Animal c;
        a.id = 1; b.id = 2; c.id = 3;
        game.players_[0].animals = {a, b, c};
        game.pairs_ = {{{1, QStringLiteral("Взаимодействие"), {}}, 0, 1, 2},
                       {{2, QStringLiteral("Сотрудничество"), {}}, 0, 2, 3}};
        game.feedAnimal(1);
        require(game.players_[0].animals[1].lightFood == 1 && game.food_supply_ == 2,
                "interaction must use one additional token from supply");
        require(game.players_[0].animals[2].food == 1 &&
                game.players_[0].animals[2].lightFood == 0,
                "cooperation must automatically produce dark food after interaction");
        require(game.pairOptions().isEmpty(), "pair effects must complete without prompting");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal a;
        EvolutionGame::Animal b;
        EvolutionGame::Animal c;
        a.id = 1; b.id = 2; c.id = 3;
        game.players_[0].animals = {a, b, c};
        game.pairs_ = {{{1, QStringLiteral("Взаимодействие"), {}}, 0, 1, 2},
                       {{2, QStringLiteral("Взаимодействие"), {}}, 0, 1, 3}};
        game.food_supply_ = 2;
        game.feedAnimal(1);
        require(game.players_[0].animals[1].food == 1 && game.players_[0].animals[2].food == 0,
                "available food must be distributed automatically in a stable order");
        require(game.phase_ == QStringLiteral("feeding") && game.feedingActionDone(),
                "turn should remain open after pair effects");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal a, b, c, d;
        a.id = 1; b.id = 2; c.id = 3; d.id = 4;
        game.players_[0].animals = {a, b};
        game.players_[1].animals = {c, d};
        game.pairs_ = {{{1, QStringLiteral("Сотрудничество"), {}}, 0, 1, 2},
                       {{2, QStringLiteral("Сотрудничество"), {}}, 0, 3, 4}};
        require(game.giveFood(1, false, false) && game.giveFood(3, false, false),
                "food events should be recorded");
        game.processPairEffects();
        require(game.players_[0].animals[1].food == 1 && game.players_[1].animals[1].food == 1,
                "effects belonging to different players must both resolve automatically");
        require(game.pairOptions().isEmpty(), "no pair choice should remain");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        EvolutionGame::Animal predator;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник"))};
        EvolutionGame::Animal victim;
        victim.id = 2;
        victim.traits = {trait(2, QStringLiteral("Отбрасывание хвоста")),
                         trait(3, QStringLiteral("Паразит")),
                         trait(4, QStringLiteral("Ядовитое"))};
        game.players_[0].animals = {predator};
        game.players_[1].animals = {victim};
        require(game.attackAnimal(1, 2), "attack against tail loss should start");
        require(game.defense().value(QStringLiteral("attacker")).toInt() == 1 &&
                game.defense().value(QStringLiteral("target")).toInt() == 2 &&
                game.defense().value(QStringLiteral("ownerIndex")).toInt() == 1 &&
                game.defense().value(QStringLiteral("cards")).toList().size() == 3,
                "defender should select any trait to discard");
        require(game.resolveDefense(QStringLiteral("tail"), 3), "discarding parasite should succeed");
        require(game.players_[1].animals.size() == 1 &&
                !game.hasTrait(game.players_[1].animals[0], QStringLiteral("Паразит")),
                "tail loss should save animal and discard the selected card");
        require(game.players_[0].animals[0].food == 1 && !game.players_[0].animals[0].poisoned,
                "attacker receives one food and is not poisoned by tail loss");
        require(game.players_[1].discard.size() == 1 && game.players_[1].discard[0].id == 3,
                "tail loss should place the discarded card in the owner's discard");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.players_[0].bot = true;
        game.bot_acting_ = true;
        EvolutionGame::Animal predator, victim;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник"))};
        victim.id = 2;
        game.players_[0].animals = {predator};
        game.players_[1].animals = {victim};
        QObject::connect(&game, &EvolutionGame::botAction, &game, [](const QVariantMap&) {});
        require(game.attackAnimal(1, 2), "bot attack should start");
        require(game.defense().isEmpty() && game.players_[1].animals.empty(),
                "an undefended attack must resolve automatically even in the interactive game");
    }
    for (int attempt = 0; attempt < 20; ++attempt) {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal predator, victim;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник"))};
        victim.id = 2;
        victim.food = 1;
        victim.traits = {trait(2, QStringLiteral("Быстрое"))};
        game.players_[0].animals = {predator};
        game.players_[1].animals = {victim};
        require(game.rollFastDefense() == 0, "rolling without an attack must fail");
        require(game.attackAnimal(1, 2), "attack against fast animal should start");
        const int roll = game.rollFastDefense();
        require(roll >= 1 && roll <= 6, "fast defense must return the actual die value");
        require(game.defense().isEmpty() && game.players_[1].animals.empty() == (roll < 4),
                "the returned die value must agree with the automatically resolved attack");
    }
    for (int defenseKind = 0; defenseKind < 3; ++defenseKind) {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal predator, victim, other;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник")), trait(4, QStringLiteral("Топотун"))};
        victim.id = 2;
        other.id = 3;
        if (defenseKind == 1)
            victim.traits = {trait(2, QStringLiteral("Отбрасывание хвоста"))};
        else if (defenseKind == 2)
            victim.traits = {trait(2, QStringLiteral("Быстрое"))};
        game.players_[0].animals = {predator};
        game.players_[1].animals = {victim, other};
        require(game.attackAnimal(1, 2), "predator attack should start");
        if (defenseKind == 1) {
            require(game.active_player_ == 0 && !game.defense().isEmpty(),
                    "the turn must wait while a defense is pending");
            require(game.resolveDefense(QStringLiteral("tail"), 2), "tail defense should resolve");
        } else if (defenseKind == 2) {
            require(game.active_player_ == 0 && !game.defense().isEmpty(),
                    "the turn must wait for the die roll");
            require(game.rollFastDefense() >= 1, "fast defense should resolve");
        }
        require(game.active_player_ == 1 && game.phase_ == QStringLiteral("transfer"),
                "predation must end the attacker's turn even when other traits are usable");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        EvolutionGame::Animal predator;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник"))};
        EvolutionGame::Animal mimic;
        mimic.id = 2;
        mimic.traits = {trait(2, QStringLiteral("Мимикрия"))};
        EvolutionGame::Animal other;
        other.id = 3;
        game.players_[0].animals = {predator};
        game.players_[1].animals = {mimic, other};
        require(game.attackAnimal(1, 2), "attack against mimicry should start");
        require(game.defense().value(QStringLiteral("alternatives")).toList().size() == 1,
                "defender should select an eligible redirect target");
        require(game.resolveDefense(QStringLiteral("mimic"), 3), "mimicry should redirect attack");
        require(game.players_[1].animals.size() == 1 && game.players_[1].animals[0].id == 2,
                "redirected prey must be eaten instead");
        require(game.players_[1].animals[0].traits[0].lastUsedRound == 1,
                "mimicry should be marked used");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal predator;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник"))};
        EvolutionGame::Animal ownPrey;
        ownPrey.id = 2;
        EvolutionGame::Animal partner;
        partner.id = 3;
        game.players_[0].animals = {ownPrey, predator, partner};
        game.pairs_ = {{{4, QStringLiteral("Сотрудничество"), {}}, 0, 2, 3}};
        require(game.attackAnimal(1, 2), "predator should be able to attack another own animal");
        require(game.players_[0].animals.size() == 2 && game.players_[0].animals[0].id == 1,
                "own prey should be removed without invalidating predator");
        require(game.players_[0].animals[0].food == 2 && game.pairs_.empty(),
                "attack should feed predator and remove pairs of prey");
        require(game.players_[0].discard.size() == 2,
                "eaten animal and its pair should enter the owner's discard");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal predator;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник"))};
        EvolutionGame::Animal victim;
        victim.id = 2;
        victim.traits = {trait(2, QStringLiteral("Быстрое")),
                         trait(3, QStringLiteral("Отбрасывание хвоста"))};
        game.players_[0].animals = {predator};
        game.players_[1].animals = {victim};
        require(game.attackAnimal(1, 2), "attack must start");
        require(!game.resolveDefense(QStringLiteral("tail"), 3),
                "tail loss cannot bypass mandatory fast roll");
        game.defense_fast_used_ = true;
        require(game.resolveDefense(QStringLiteral("tail"), 3),
                "tail loss should remain available after fast roll");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal animal;
        animal.id = 1;
        animal.traits = {trait(1, QStringLiteral("Паразит")),
                         trait(2, QStringLiteral("Жировой запас")),
                         trait(3, QStringLiteral("Жировой запас"))};
        animal.traits[1].fatStored = animal.traits[2].fatStored = true;
        game.players_[0].animals = {animal};
        require(!game.useFat(1, 3), "cannot use more fat than stored");
        require(game.useFat(1, 1), "one fat reserve should be usable");
        require(game.players_[0].animals[0].food == 1 &&
                game.players_[0].animals[0].traits[2].fatStored,
                "chosen quantity should leave remaining fat stored");
        require(!game.useFat(1, 1), "fat is a primary feeding action");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        EvolutionGame::Animal pirate;
        pirate.id = 1;
        pirate.traits = {trait(1, QStringLiteral("Пиратство")), trait(2, QStringLiteral("Большой")),
                         trait(4, QStringLiteral("Топотун")), trait(5, QStringLiteral("Спячка"))};
        EvolutionGame::Animal victim;
        victim.id = 2;
        victim.traits = {trait(3, QStringLiteral("Большой")), trait(6, QStringLiteral("Паразит"))};
        victim.food = victim.lightFood = 1;
        game.players_[0].animals = {pirate};
        game.players_[1].animals = {victim};
        game.feedAnimal(999);
        require(game.canActivateTrait(game.players_[0].animals[0], game.players_[0].animals[0].traits[0], 0),
                "an unsuccessful feeding must not block traits");
        require(game.activateTrait(1, 4), "grazing must be usable before taking food");
        game.feedAnimal(1);
        require(!game.canActivateTrait(game.players_[0].animals[0], game.players_[0].animals[0].traits[0], 0) &&
                !game.canActivateTrait(game.players_[0].animals[0], game.players_[0].animals[0].traits[3], 0),
                "manual traits must be unavailable to a human after taking food");
        require(!game.stealFood(1, 2, true) && !game.activateTrait(1, 5),
                "direct manual trait actions must be rejected after taking food");
        QByteArray snapshot;
        QDataStream out(&snapshot, QIODevice::WriteOnly);
        out.setVersion(QDataStream::Qt_5_6);
        game.writeState(out);
        EvolutionGame restored(nullptr, false);
        QDataStream in(&snapshot, QIODevice::ReadOnly);
        in.setVersion(QDataStream::Qt_5_6);
        require(restored.readState(in) && !restored.stealFood(1, 2, true),
                "saved games must retain the manual trait restriction");
        snapshot[7] = char(1);
        snapshot.chop(1);
        EvolutionGame legacy(nullptr, false);
        QDataStream legacyIn(&snapshot, QIODevice::ReadOnly);
        legacyIn.setVersion(QDataStream::Qt_5_6);
        require(legacy.readState(legacyIn) && !legacy.stealFood(1, 2, true),
                "legacy saves must load conservatively after a completed human feeding action");
        const int remaining = game.food_supply_;
        game.feedAnimal(1);
        require(game.food_supply_ == remaining, "a second primary feeding action must be rejected");
        game.passFeeding();
        require(game.phase_ == QStringLiteral("transfer") && game.active_player_ == 1,
                "ending a feeding action must advance to the next player");
        game.acknowledgeTransfer();
        game.feedAnimal(2);
        game.passFeeding();
        game.acknowledgeTransfer();
        require(game.active_player_ == 0 && game.stealFood(1, 2, true),
                "manual traits must become available again on the next turn");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        game.players_[0].bot = true;
        game.bot_acting_ = true;
        EvolutionGame::Animal pirate, victim;
        pirate.id = 1;
        pirate.traits = {trait(1, QStringLiteral("Пиратство")), trait(2, QStringLiteral("Большой"))};
        victim.id = 2;
        victim.food = victim.lightFood = 1;
        victim.traits = {trait(3, QStringLiteral("Большой"))};
        game.players_[0].animals = {pirate};
        game.players_[1].animals = {victim};
        game.feedAnimal(1);
        require(game.canActivateTrait(game.players_[0].animals[0], game.players_[0].animals[0].traits[0], 0) &&
                game.stealFood(1, 2, true), "bots must retain their existing ability to use piracy after feeding");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        game.food_supply_ = 0;
        EvolutionGame::Animal pirate;
        pirate.id = 1;
        pirate.traits = {trait(1, QStringLiteral("Пиратство"))};
        EvolutionGame::Animal prey;
        prey.id = 2;
        EvolutionGame::Animal predator;
        predator.id = 3;
        predator.traits = {trait(3, QStringLiteral("Хищник")), trait(4, QStringLiteral("Паразит"))};
        game.players_[0].animals = {pirate, prey};
        game.players_[1].animals = {predator};
        game.passFeeding();
        game.acknowledgeTransfer();
        require(game.attackAnimal(3, 2), "predator should make food available");
        game.passFeeding();
        require(game.phase_ == QStringLiteral("transfer") && game.active_player_ == 0,
                "a previously passing player must receive another turn after a change");
        game.acknowledgeTransfer();
        require(game.stealFood(1, 3, false), "pirate should take newly available food");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        EvolutionGame::Animal survivorA, survivorB, dead;
        survivorA.id = 1; survivorA.food = 1;
        survivorB.id = 2; survivorB.food = 1;
        dead.id = 3;
        dead.traits = {trait(5, QStringLiteral("Большой"))};
        game.players_[0].animals = {survivorA, dead};
        game.players_[1].animals = {survivorB};
        game.pairs_ = {{{6, QStringLiteral("Сотрудничество"), {}}, 0, 1, 3}};
        game.final_round_ = true;
        game.finishRound();
        const QVariantList result = game.players();
        require(game.players_[0].discard.size() == 3, "discard must include animal, traits and pair once");
        require(result[0].toMap().value(QStringLiteral("winner")).toBool() &&
                !result[1].toMap().value(QStringLiteral("winner")).toBool(),
                "discard breaks ties between equal scores");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.round_ = 1;
        game.food_supply_ = 0;
        game.players_[0].bot = true;
        EvolutionGame::Animal sleeper;
        sleeper.id = 1;
        sleeper.traits = {trait(1, QStringLiteral("Спячка"))};
        game.players_[0].animals = {sleeper};
        game.playBotFeeding();
        require(game.players_[0].animals[0].sleeping, "bot should use hibernation when food is exhausted");
        require(game.phase_ == QStringLiteral("result"),
                "players without available actions should be passed automatically");
    }
    {
        EvolutionGame game(nullptr, false);
        setup(game);
        game.players_[0].bot = true;
        game.heuristic_bots_ = true;
        EvolutionGame::Animal predator, prey;
        predator.id = 1;
        predator.traits = {trait(1, QStringLiteral("Хищник"))};
        prey.id = 2;
        prey.traits = {trait(2, QStringLiteral("Отбрасывание хвоста"))};
        game.players_[0].animals = {predator};
        game.players_[1].animals = {prey};
        game.playBotFeeding();
        require(!game.defense().isEmpty(), "bot should attack and wait for human defense");
        require(game.resolveDefense(QStringLiteral("tail"), 2), "human should defend against bot");
        require(game.activePlayer() == 1 && game.phase() == QStringLiteral("feeding"),
                "bot must complete its turn after the human chooses defense");
    }
    for (int run = 0; run < 30; ++run) {
        EvolutionGame game(nullptr, false);
        require(game.startGame(4, 3), "game with three bots should start");
        int steps = 0;
        while (!game.gameFinished() && ++steps < 10000) {
            if (game.phase() == QStringLiteral("transfer")) {
                game.acknowledgeTransfer();
            } else if (game.phase() == QStringLiteral("development")) {
                if (game.hand().isEmpty())
                    game.passDevelopment();
                else
                    game.playAnimal(0);
            } else if (game.phase() == QStringLiteral("roll")) {
                if (game.foodRoll().isEmpty())
                    require(game.rollFood(), "food dice should roll");
                require(game.finishFoodRoll(), "food dice should complete");
            } else if (!game.defense().isEmpty()) {
                const QVariantMap defense = game.defense();
                if (defense.value(QStringLiteral("fast")).toBool()) {
                    game.resolveDefense(QStringLiteral("fast"));
                } else if (!defense.value(QStringLiteral("alternatives")).toList().isEmpty()) {
                    game.resolveDefense(QStringLiteral("mimic"),
                        defense.value(QStringLiteral("alternatives")).toList().first().toMap().value(QStringLiteral("id")).toInt());
                } else if (!defense.value(QStringLiteral("cards")).toList().isEmpty()) {
                    game.resolveDefense(QStringLiteral("tail"),
                        defense.value(QStringLiteral("cards")).toList().first().toMap().value(QStringLiteral("id")).toInt());
                } else {
                    game.resolveDefense(QStringLiteral("accept"));
                }
            } else if (game.phase() == QStringLiteral("feeding")) {
                if (!game.feedingActionDone() && game.foodSupply() > 0 && game.activePlayerHungry()) {
                    for (const auto& animal : game.players_[static_cast<std::size_t>(game.activePlayer())].animals) {
                        if (game.canReceiveFood(animal)) {
                            game.feedAnimal(animal.id);
                            break;
                        }
                    }
                } else {
                    game.passFeeding();
                }
            } else if (game.phase() == QStringLiteral("result")) {
                game.nextRound();
            } else {
                require(false, "unexpected game phase during bot game");
            }
        }
        require(game.gameFinished(), "game with bots must finish without stalling");
    }
    {
        QTemporaryDir directory;
        require(directory.isValid(), "temporary save directory must be available");
        qputenv("XDG_DATA_HOME", directory.path().toUtf8());
        QCoreApplication::setOrganizationName(QStringLiteral("EvolutionTest"));
        QCoreApplication::setApplicationName(QStringLiteral("SaveTest"));
        QByteArray snapshot;
        {
            EvolutionGame game;
            require(game.startGame(2, 0), "saved game should start");
            game.playAnimal(0);
            require(game.phase() == QStringLiteral("transfer"), "turn should end in transfer");
            QCoreApplication::processEvents();
            require(game.persistenceError().isEmpty(), "turn should save successfully");
            QDataStream out(&snapshot, QIODevice::WriteOnly);
            out.setVersion(QDataStream::Qt_5_6);
            game.writeState(out);
        }
        {
            EvolutionGame game;
            require(game.started() && game.phase() == QStringLiteral("transfer"),
                    "saved transfer should be restored");
            QByteArray restored;
            QDataStream out(&restored, QIODevice::WriteOnly);
            out.setVersion(QDataStream::Qt_5_6);
            game.writeState(out);
            require(snapshot == restored, "restored game state should match the saved state");
            game.acknowledgeTransfer();
            game.playAnimal(0);
        }
        {
            EvolutionGame game;
            require(game.started() && game.phase() == QStringLiteral("transfer"),
                    "latest turn should survive restart");
            require(game.players_[0].animals.size() == 1 && game.players_[1].animals.size() == 1,
                    "both players' animals should survive restart");
        }
        QFile corrupt(QStandardPaths::writableLocation(QStandardPaths::AppDataLocation) + QStringLiteral("/game.dat"));
        require(corrupt.open(QIODevice::WriteOnly | QIODevice::Truncate), "test save must open");
        require(corrupt.write("bad") == 3, "test save must be corrupted");
        corrupt.close();
        {
            EvolutionGame game;
            require(!game.started() && !game.persistenceError().isEmpty(),
                    "corrupt save must be reported without loading");
        }
        require(corrupt.open(QIODevice::ReadOnly) && corrupt.readAll() == QByteArray("bad"),
                "corrupt save must not be overwritten on startup");
    }
    return 0;
}
