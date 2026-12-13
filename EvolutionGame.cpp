#include "EvolutionGame.h"

#include "EvolutionBot.h"

#include <QDataStream>
#include <QDir>
#include <QFile>
#include <QMetaMethod>
#include <QSaveFile>
#include <QStandardPaths>
#include <QTimer>
#include <QVariantMap>

#include <algorithm>
#include <array>
#include <cstddef>
#include <random>

namespace {

const std::array<QString, 4> playerColors = {{
    QStringLiteral("#d96a46"),
    QStringLiteral("#488b9b"),
    QStringLiteral("#91a754"),
    QStringLiteral("#a16f9c")
}};

struct TraitCards
{
    QString trait;
    int count;
    bool doubleSided;
};

const std::array<TraitCards, 17> traitCounts = {{
    {QStringLiteral("Водоплавающее"), 8, false},
    {QStringLiteral("Большой"), 8, true},
    {QStringLiteral("Сотрудничество"), 8, true},
    {QStringLiteral("Паразит"), 8, true},
    {QStringLiteral("Быстрое"), 4, false},
    {QStringLiteral("Мимикрия"), 4, false},
    {QStringLiteral("Падальщик"), 4, false},
    {QStringLiteral("Симбиоз"), 4, false},
    {QStringLiteral("Пиратство"), 4, false},
    {QStringLiteral("Отбрасывание хвоста"), 4, false},
    {QStringLiteral("Взаимодействие"), 4, true},
    {QStringLiteral("Топотун"), 4, true},
    {QStringLiteral("Спячка"), 4, true},
    {QStringLiteral("Ядовитое"), 4, true},
    {QStringLiteral("Норное"), 4, true},
    {QStringLiteral("Камуфляж"), 4, true},
    {QStringLiteral("Острое зрение"), 4, true}
}};

} // namespace

EvolutionGame::EvolutionGame(QObject* parent, bool persistenceEnabled)
    : QObject(parent)
{
    if (persistenceEnabled) {
        loadGame();
        save_timer_ = new QTimer(this);
        save_timer_->setSingleShot(true);
        connect(save_timer_, &QTimer::timeout, this, &EvolutionGame::saveGame);
        connect(this, &EvolutionGame::stateChanged, this, [this]() { save_timer_->start(0); });
        scheduleAutoPassFeeding();
        QTimer::singleShot(0, this, [this]() {
            if (phase_ == QStringLiteral("development") && isHumanTurn() &&
                players_[static_cast<std::size_t>(active_player_)].hand.empty())
                advanceDevelopment();
        });
    }
}

EvolutionGame::~EvolutionGame()
{
    if (save_timer_ && save_timer_->isActive())
        saveGame();
}

QString EvolutionGame::persistenceError() const
{
    return persistence_error_;
}

void EvolutionGame::setPersistenceError(const QString& error)
{
    if (persistence_error_ == error)
        return;
    persistence_error_ = error;
    emit persistenceErrorChanged();
}

void EvolutionGame::writeState(QDataStream& out) const
{
    auto card = [&out](const Card& c) { out << c.id << c.trait << c.secondaryTrait; };
    auto cards = [&out, &card](const std::vector<Card>& list) {
        out << quint32(list.size());
        for (const Card& c : list) card(c);
    };
    out << quint32(0x45564f31) << quint32(2);
    out << phase_ << resumePhase_ << status_ << food_roll_ << testLog_;
    out << active_player_ << first_player_ << food_supply_ << round_ << next_card_id_
        << next_animal_id_ << feeding_turn_ << transfer_pending_ << final_round_
        << game_finished_ << defense_attacker_ << defense_target_ << defense_original_target_
        << defense_fast_used_ << defense_original_fast_used_ << defense_redirected_
        << feeding_action_done_ << feeding_turn_changed_ << consecutive_passes_;
    cards(deck_);
    out << quint32(players_.size());
    for (const Player& player : players_) {
        out << player.name << player.color << player.bot << player.passedDevelopment << player.score;
        cards(player.hand);
        cards(player.discard);
        out << quint32(player.animals.size());
        for (const Animal& animal : player.animals) {
            out << animal.id;
            card(animal.card);
            out << animal.food << animal.lightFood << animal.predatorUsed << animal.poisoned << animal.sleeping;
            out << quint32(animal.traits.size());
            for (const AppliedTrait& trait : animal.traits) {
                card(trait.card);
                out << trait.propertyIndex << trait.fatStored << trait.lastUsedTurn << trait.lastUsedRound;
            }
        }
    }
    out << quint32(pairs_.size());
    for (const PairTrait& pair : pairs_) {
        card(pair.card);
        out << pair.propertyIndex << pair.firstId << pair.secondId << pair.lastUsedTurn;
    }
    out << quint32(food_events_.size());
    for (const FoodEvent& event : food_events_)
        out << event.animalId << event.fromSupply;
    out << human_took_supply_food_;
}

bool EvolutionGame::readState(QDataStream& in)
{
    quint32 magic = 0, version = 0;
    in >> magic >> version;
    if (magic != 0x45564f31 || (version != 1 && version != 2))
        return false;
    auto count = [&in](quint32 max) {
        quint32 value = 0;
        in >> value;
        if (value > max) in.setStatus(QDataStream::ReadCorruptData);
        return value > max ? quint32(0) : value;
    };
    auto card = [&in](Card& c) { in >> c.id >> c.trait >> c.secondaryTrait; };
    auto cards = [&in, &count, &card](std::vector<Card>& list) {
        const quint32 size = count(1000);
        list.resize(size);
        for (Card& c : list) card(c);
    };
    in >> phase_ >> resumePhase_ >> status_ >> food_roll_ >> testLog_;
    in >> active_player_ >> first_player_ >> food_supply_ >> round_ >> next_card_id_
       >> next_animal_id_ >> feeding_turn_ >> transfer_pending_ >> final_round_
       >> game_finished_ >> defense_attacker_ >> defense_target_ >> defense_original_target_
       >> defense_fast_used_ >> defense_original_fast_used_ >> defense_redirected_
       >> feeding_action_done_ >> feeding_turn_changed_ >> consecutive_passes_;
    cards(deck_);
    players_.resize(count(4));
    for (Player& player : players_) {
        in >> player.name >> player.color >> player.bot >> player.passedDevelopment >> player.score;
        cards(player.hand);
        cards(player.discard);
        player.animals.resize(count(1000));
        for (Animal& animal : player.animals) {
            in >> animal.id;
            card(animal.card);
            in >> animal.food >> animal.lightFood >> animal.predatorUsed >> animal.poisoned >> animal.sleeping;
            animal.traits.resize(count(1000));
            for (AppliedTrait& trait : animal.traits) {
                card(trait.card);
                in >> trait.propertyIndex >> trait.fatStored >> trait.lastUsedTurn >> trait.lastUsedRound;
            }
        }
    }
    pairs_.resize(count(1000));
    for (PairTrait& pair : pairs_) {
        card(pair.card);
        in >> pair.propertyIndex >> pair.firstId >> pair.secondId >> pair.lastUsedTurn;
    }
    food_events_.resize(count(1000));
    for (FoodEvent& event : food_events_)
        in >> event.animalId >> event.fromSupply;
    if (version >= 2)
        in >> human_took_supply_food_;
    else
        // Older saves cannot distinguish feeding from other completed actions.
        human_took_supply_food_ = phase_ == QStringLiteral("feeding") &&
            feeding_action_done_ && isHumanTurn();
    const bool menu = phase_ == QStringLiteral("menu");
    const bool validPhase = menu || phase_ == QStringLiteral("development") || phase_ == QStringLiteral("roll") ||
                            phase_ == QStringLiteral("feeding") || phase_ == QStringLiteral("transfer") ||
                            phase_ == QStringLiteral("result");
    return in.status() == QDataStream::Ok && in.atEnd() && validPhase &&
           (menu || (playerCount() >= 2 && active_player_ >= 0 && active_player_ < playerCount() &&
                     first_player_ >= 0 && first_player_ < playerCount()));
}

void EvolutionGame::saveGame()
{
    const QString directory = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    if (directory.isEmpty() || !QDir().mkpath(directory)) {
        setPersistenceError(QStringLiteral("Не удалось создать каталог сохранений."));
        return;
    }
    QSaveFile file(directory + QStringLiteral("/game.dat"));
    if (!file.open(QIODevice::WriteOnly)) {
        setPersistenceError(QStringLiteral("Не удалось сохранить партию: %1").arg(file.errorString()));
        return;
    }
    QDataStream stream(&file);
    stream.setVersion(QDataStream::Qt_5_6);
    writeState(stream);
    if (stream.status() != QDataStream::Ok || !file.commit()) {
        setPersistenceError(QStringLiteral("Не удалось сохранить партию: %1").arg(file.errorString()));
        return;
    }
    setPersistenceError(QString());
}

void EvolutionGame::loadGame()
{
    const QString directory = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    QFile file(directory + QStringLiteral("/game.dat"));
    if (!file.exists())
        return;
    if (!file.open(QIODevice::ReadOnly) || file.size() > 1024 * 1024) {
        setPersistenceError(QStringLiteral("Не удалось открыть сохранённую партию."));
        return;
    }
    QDataStream stream(&file);
    stream.setVersion(QDataStream::Qt_5_6);
    if (!readState(stream)) {
        players_.clear();
        deck_.clear();
        pairs_.clear();
        food_events_.clear();
        phase_ = QStringLiteral("menu");
        setPersistenceError(QStringLiteral("Сохранение повреждено или имеет неподдерживаемый формат."));
    }
}

bool EvolutionGame::started() const
{
    return phase_ != QStringLiteral("menu");
}

int EvolutionGame::playerCount() const
{
    return static_cast<int>(players_.size());
}

int EvolutionGame::activePlayer() const
{
    return active_player_;
}

int EvolutionGame::foodSupply() const
{
    return food_supply_;
}

bool EvolutionGame::activePlayerHungry() const
{
    if (active_player_ < 0 || active_player_ >= playerCount())
        return false;
    const Player& player = players_[static_cast<std::size_t>(active_player_)];
    return std::any_of(player.animals.begin(), player.animals.end(),
                       [this](const Animal& animal) {
                           return canReceiveFood(animal);
                       });
}

bool EvolutionGame::feedingActionDone() const
{
    return feeding_action_done_;
}

bool EvolutionGame::gameFinished() const
{
    return game_finished_;
}

int EvolutionGame::round() const
{
    return round_;
}

int EvolutionGame::cardsRemaining() const
{
    return static_cast<int>(deck_.size());
}

QString EvolutionGame::phase() const
{
    return phase_;
}

QString EvolutionGame::phaseTitle() const
{
    if (phase_ == QStringLiteral("transfer"))
        return QStringLiteral("Передача устройства");
    if (phase_ == QStringLiteral("development"))
        return QStringLiteral("Развитие");
    if (phase_ == QStringLiteral("feeding"))
        return QStringLiteral("Питание");
    if (phase_ == QStringLiteral("roll"))
        return QStringLiteral("Бросок кубиков");
    if (phase_ == QStringLiteral("result"))
        return game_finished_ ? QStringLiteral("Итоги игры") : QStringLiteral("Итоги раунда");
    return QStringLiteral("Эволюция");
}

QString EvolutionGame::status() const
{
    return status_;
}

QString EvolutionGame::foodRoll() const
{
    return food_roll_;
}

QVariantList EvolutionGame::players() const
{
    QVariantList result;
    for (int playerIndex = 0; playerIndex < playerCount(); ++playerIndex) {
        const Player& player = players_[static_cast<std::size_t>(playerIndex)];
        QVariantMap playerData;
        playerData.insert(QStringLiteral("index"), playerIndex);
        playerData.insert(QStringLiteral("name"), player.name);
        playerData.insert(QStringLiteral("color"), player.color);
        playerData.insert(QStringLiteral("bot"), player.bot);
        playerData.insert(QStringLiteral("current"), playerIndex == active_player_);
        playerData.insert(QStringLiteral("handCount"), static_cast<int>(player.hand.size()));
        playerData.insert(QStringLiteral("score"), player.score);
        playerData.insert(QStringLiteral("discardCount"), static_cast<int>(player.discard.size()));
        bool winner = game_finished_;
        for (const Player& other : players_) {
            if (other.score > player.score ||
                (other.score == player.score && other.discard.size() > player.discard.size()))
                winner = false;
        }
        playerData.insert(QStringLiteral("winner"), winner);

        QVariantList animalList;
        for (const Animal& animal : player.animals) {
            QVariantMap animalData;
            animalData.insert(QStringLiteral("id"), animal.id);
            QVariantList traits;
            for (const AppliedTrait& trait : animal.traits) {
                QVariantMap cardData;
                cardData.insert(QStringLiteral("id"), trait.card.id);
                cardData.insert(QStringLiteral("trait"), trait.card.trait);
                cardData.insert(QStringLiteral("secondaryTrait"), trait.card.secondaryTrait);
                cardData.insert(QStringLiteral("propertyIndex"), trait.propertyIndex);
                cardData.insert(QStringLiteral("usable"), canActivateTrait(animal, trait, playerIndex));
                cardData.insert(QStringLiteral("fatStored"), trait.fatStored);
                traits.append(cardData);
            }
            for (const PairTrait& pair : pairs_) {
                if (pair.firstId != animal.id && pair.secondId != animal.id)
                    continue;
                QVariantMap cardData;
                cardData.insert(QStringLiteral("id"), pair.card.id);
                cardData.insert(QStringLiteral("trait"), pair.card.trait);
                cardData.insert(QStringLiteral("secondaryTrait"), pair.card.secondaryTrait);
                cardData.insert(QStringLiteral("propertyIndex"), pair.propertyIndex);
                cardData.insert(QStringLiteral("partnerId"), pair.firstId == animal.id ? pair.secondId : pair.firstId);
                cardData.insert(QStringLiteral("symbiont"), pair.firstId == animal.id);
                cardData.insert(QStringLiteral("usable"), false);
                traits.append(cardData);
            }
            animalData.insert(QStringLiteral("traits"), traits);
            animalData.insert(QStringLiteral("food"), animal.food);
            animalData.insert(QStringLiteral("lightFood"), animal.lightFood);
            animalData.insert(QStringLiteral("darkFood"), animal.food - animal.lightFood);
            animalData.insert(QStringLiteral("need"), animalNeed(animal));
            animalData.insert(QStringLiteral("hungry"), !isFed(animal));
            animalData.insert(QStringLiteral("sleeping"), animal.sleeping);
            animalList.append(animalData);
        }
        playerData.insert(QStringLiteral("animals"), animalList);
        QVariantList pairList;
        for (const PairTrait& pair : pairs_) {
            int owner = -1;
            if (findAnimal(pair.firstId, &owner) < 0 || owner != playerIndex)
                continue;
            QVariantMap pairData;
            pairData.insert(QStringLiteral("id"), pair.card.id);
            pairData.insert(QStringLiteral("trait"), pair.card.trait);
            pairData.insert(QStringLiteral("secondaryTrait"), pair.card.secondaryTrait);
            pairData.insert(QStringLiteral("propertyIndex"), pair.propertyIndex);
            pairData.insert(QStringLiteral("firstId"), pair.firstId);
            pairData.insert(QStringLiteral("secondId"), pair.secondId);
            pairList.append(pairData);
        }
        playerData.insert(QStringLiteral("pairs"), pairList);
        result.append(playerData);
    }
    return result;
}

QVariantList EvolutionGame::hand() const
{
    QVariantList result;
    if (!isHumanTurn() || phase_ != QStringLiteral("development") || transfer_pending_)
        return result;

    const Player& player = players_[static_cast<std::size_t>(active_player_)];
    for (const Card& card : player.hand) {
        QVariantMap cardData;
        cardData.insert(QStringLiteral("id"), card.id);
        cardData.insert(QStringLiteral("trait"), card.trait);
        cardData.insert(QStringLiteral("secondaryTrait"), card.secondaryTrait);
        result.append(cardData);
    }
    return result;
}

QVariantList EvolutionGame::testLog() const
{
    QVariantList result;
    for (const QString& line : testLog_)
        result.append(line);
    return result;
}

QVariantMap EvolutionGame::defense() const
{
    QVariantMap result;
    int attackerOwner = -1;
    int targetOwner = -1;
    const int attackerIndex = findAnimal(defense_attacker_, &attackerOwner);
    const int targetIndex = findAnimal(defense_target_, &targetOwner);
    if (attackerIndex < 0 || targetIndex < 0)
        return result;
    const Animal& attacker = players_[static_cast<std::size_t>(attackerOwner)].animals[static_cast<std::size_t>(attackerIndex)];
    const Animal& target = players_[static_cast<std::size_t>(targetOwner)].animals[static_cast<std::size_t>(targetIndex)];
    result.insert(QStringLiteral("attacker"), attacker.id);
    result.insert(QStringLiteral("target"), target.id);
    result.insert(QStringLiteral("owner"), players_[static_cast<std::size_t>(targetOwner)].name);
    result.insert(QStringLiteral("ownerIndex"), targetOwner);
    result.insert(QStringLiteral("fast"), hasTrait(target, QStringLiteral("Быстрое")) && !defense_fast_used_);
    QVariantList alternatives;
    const auto mimic = std::find_if(target.traits.begin(), target.traits.end(),
        [](const AppliedTrait& trait) { return trait.name() == QStringLiteral("Мимикрия"); });
    if (!defense_redirected_ && mimic != target.traits.end() && mimic->lastUsedRound != round_) {
        for (const Animal& candidate : players_[static_cast<std::size_t>(targetOwner)].animals) {
            if (candidate.id != target.id && candidate.id != attacker.id && canAttackTarget(attacker, candidate)) {
                QVariantMap option;
                option.insert(QStringLiteral("id"), candidate.id);
                alternatives.append(option);
            }
        }
    }
    result.insert(QStringLiteral("alternatives"), alternatives);
    QVariantList cards;
    if (hasTrait(target, QStringLiteral("Отбрасывание хвоста"))) {
        for (const AppliedTrait& trait : target.traits) {
            QVariantMap option;
            option.insert(QStringLiteral("id"), trait.card.id);
            option.insert(QStringLiteral("name"), trait.name());
            cards.append(option);
        }
        for (const PairTrait& pair : pairs_) {
            if (pair.firstId == target.id || pair.secondId == target.id) {
                QVariantMap option;
                option.insert(QStringLiteral("id"), pair.card.id);
                option.insert(QStringLiteral("name"), pair.name());
                cards.append(option);
            }
        }
    }
    result.insert(QStringLiteral("cards"), cards);
    return result;
}

QVariantList EvolutionGame::pairOptions() const
{
    QVariantList result;
    for (int eventIndex = 0; eventIndex < static_cast<int>(food_events_.size()); ++eventIndex) {
        const FoodEvent& event = food_events_[static_cast<std::size_t>(eventIndex)];
        for (const PairTrait& pair : pairs_) {
            if (pair.lastUsedTurn == feeding_turn_ ||
                (pair.firstId != event.animalId && pair.secondId != event.animalId))
                continue;
            const bool interaction = pair.name() == QStringLiteral("Взаимодействие");
            if (pair.name() != QStringLiteral("Сотрудничество") && !interaction)
                continue;
            if (interaction && (!event.fromSupply || food_supply_ <= 0))
                continue;
            const int partnerId = pair.firstId == event.animalId ? pair.secondId : pair.firstId;
            int owner = -1;
            const int index = findAnimal(partnerId, &owner);
            if (index < 0 || !canReceiveFood(players_[static_cast<std::size_t>(owner)]
                                                  .animals[static_cast<std::size_t>(index)]))
                continue;
            bool duplicate = false;
            for (const QVariant& existing : result) {
                const QVariantMap option = existing.toMap();
                if (option.value(QStringLiteral("id")).toInt() == pair.card.id &&
                    option.value(QStringLiteral("source")).toInt() == event.animalId) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate)
                continue;
            QVariantMap option;
            option.insert(QStringLiteral("id"), pair.card.id);
            option.insert(QStringLiteral("name"), pair.name());
            option.insert(QStringLiteral("source"), event.animalId);
            option.insert(QStringLiteral("target"), partnerId);
            option.insert(QStringLiteral("owner"), players_[static_cast<std::size_t>(owner)].name);
            option.insert(QStringLiteral("ownerIndex"), owner);
            option.insert(QStringLiteral("event"), eventIndex);
            result.append(option);
        }
    }
    if (result.isEmpty())
        return result;
    int chosenOwner = -1;
    int closest = playerCount();
    for (const QVariant& item : result) {
        const int owner = item.toMap().value(QStringLiteral("ownerIndex")).toInt();
        const int distance = (owner - active_player_ + playerCount()) % playerCount();
        if (distance < closest) {
            closest = distance;
            chosenOwner = owner;
        }
    }
    QVariantList ownerOptions;
    for (const QVariant& item : result)
        if (item.toMap().value(QStringLiteral("ownerIndex")).toInt() == chosenOwner)
            ownerOptions.append(item);
    return ownerOptions;
}

bool EvolutionGame::resolvePair(int cardId, int sourceId)
{
    const QVariantList options = pairOptions();
    const auto selected = std::find_if(options.begin(), options.end(), [cardId, sourceId](const QVariant& item) {
        const QVariantMap option = item.toMap();
        return option.value(QStringLiteral("id")).toInt() == cardId &&
            option.value(QStringLiteral("source")).toInt() == sourceId;
    });
    if (selected == options.end()) {
        setStatus(QStringLiteral("Это парное свойство сейчас недоступно."));
        return false;
    }
    for (PairTrait& pair : pairs_) {
        if (pair.card.id != cardId)
            continue;
        const bool interaction = pair.name() == QStringLiteral("Взаимодействие");
        const int partnerId = pair.firstId == sourceId ? pair.secondId : pair.firstId;
        pair.lastUsedTurn = feeding_turn_;
        if (interaction)
            --food_supply_;
        giveFood(partnerId, interaction, interaction);
        appendLog(QStringLiteral("«%1»: животное %2 получило еду.").arg(pair.name()).arg(partnerId));
        return true;
    }
    return false;
}

void EvolutionGame::finishFeedingAction(bool endTurn)
{
    feeding_action_done_ = true;
    feeding_turn_changed_ = true;
    processPairEffects();
    if (endTurn) {
        endFeedingTurn();
        return;
    }
    if (!bot_acting_ && phase_ == QStringLiteral("feeding") &&
        players_[static_cast<std::size_t>(active_player_)].bot)
        playBotFeeding();
    else if (!bot_acting_)
        scheduleAutoPassFeeding();
}

bool EvolutionGame::hasFeedingAction() const
{
    if (phase_ != QStringLiteral("feeding") || transfer_pending_ || !isHumanTurn() ||
        defense_attacker_ >= 0 || !pairOptions().isEmpty())
        return false;
    if (!feeding_action_done_ && food_supply_ > 0 && activePlayerHungry())
        return true;
    const Player& player = players_[static_cast<std::size_t>(active_player_)];
    for (const Animal& animal : player.animals)
        for (const AppliedTrait& trait : animal.traits)
            if (canActivateTrait(animal, trait, active_player_))
                return true;
    return false;
}

bool EvolutionGame::autoPassFeeding()
{
    if (phase_ != QStringLiteral("feeding") || transfer_pending_ || !isHumanTurn() ||
        defense_attacker_ >= 0 || !pairOptions().isEmpty() || hasFeedingAction())
        return false;
    appendLog(QStringLiteral("%1: нет доступных действий, ход завершён автоматически.")
              .arg(players_[static_cast<std::size_t>(active_player_)].name));
    passFeeding();
    return true;
}

void EvolutionGame::scheduleAutoPassFeeding()
{
    const int player = active_player_;
    const int turn = feeding_turn_;
    QTimer::singleShot(0, this, [this, player, turn]() {
        if (active_player_ == player && feeding_turn_ == turn)
            autoPassFeeding();
    });
}

void EvolutionGame::processPairEffects()
{
    for (;;) {
        const QVariantList options = pairOptions();
        if (options.isEmpty())
            break;
        const QVariantMap option = options.first().toMap();
        if (!resolvePair(option.value(QStringLiteral("id")).toInt(),
                         option.value(QStringLiteral("source")).toInt()))
            return;
    }
    food_events_.clear();
    emit stateChanged();
}

bool EvolutionGame::startGame(int playerCountValue, int botCount)
{
    if (playerCountValue < 2 || playerCountValue > 4 ||
        botCount < 0 || botCount >= playerCountValue) {
        setStatus(QStringLiteral("Выберите от 2 до 4 игроков и оставьте хотя бы одного человека."));
        return false;
    }

    players_.clear();
    pairs_.clear();
    food_events_.clear();
    testLog_.clear();
    round_ = 1;
    std::random_device randomDevice;
    std::mt19937 generator(randomDevice());
    std::uniform_int_distribution<int> firstPlayer(0, playerCountValue - 1);
    first_player_ = firstPlayer(generator);
    active_player_ = first_player_;
    food_supply_ = 0;
    food_roll_.clear();
    next_card_id_ = 1;
    next_animal_id_ = 1;
    transfer_pending_ = false;
    feeding_turn_ = 0;
    final_round_ = false;
    game_finished_ = false;
    defense_attacker_ = -1;
    defense_target_ = -1;
    feeding_action_done_ = false;
    human_took_supply_food_ = false;
    feeding_turn_changed_ = false;
    consecutive_passes_ = 0;
    bot_acting_ = false;

    const std::array<QString, 4> names = {{
        QStringLiteral("Игрок 1"),
        QStringLiteral("Игрок 2"),
        QStringLiteral("Игрок 3"),
        QStringLiteral("Игрок 4")
    }};
    const int humanCount = playerCountValue - botCount;
    for (int i = 0; i < playerCountValue; ++i) {
        Player player;
        player.name = names[static_cast<std::size_t>(i)];
        player.color = playerColors[static_cast<std::size_t>(i)];
        player.bot = i >= humanCount;
        players_.push_back(player);
    }

    createDeck(playerCountValue);
    for (Player& player : players_)
        drawCards(player, 6);

    phase_ = QStringLiteral("development");
    status_ = QStringLiteral("Раунд 1. Разыграйте карты как животных или свойства.");
    appendLog(QStringLiteral("Начата партия: %1 игрока(ов), %2 бота(ов).")
              .arg(playerCountValue).arg(botCount));
    appendLog(QStringLiteral("На руку каждому игроку выдано по 6 карт."));
    appendLog(QStringLiteral("Первый игрок: %1.").arg(players_[static_cast<std::size_t>(first_player_)].name));
    if (players_[static_cast<std::size_t>(active_player_)].bot)
        playBotDevelopment();
    else
        emit stateChanged();
    return true;
}

void EvolutionGame::acknowledgeTransfer()
{
    if (phase_ != QStringLiteral("transfer") || !transfer_pending_)
        return;

    transfer_pending_ = false;
    phase_ = resumePhase_;
    status_ = phase_ == QStringLiteral("development")
        ? QStringLiteral("%1: разыграйте карту или спасуйте.")
              .arg(players_[static_cast<std::size_t>(active_player_)].name)
        : QStringLiteral("%1: выберите животное для кормления или пропустите ход.")
              .arg(players_[static_cast<std::size_t>(active_player_)].name);
    appendLog(QStringLiteral("Устройство передано: %1.")
              .arg(players_[static_cast<std::size_t>(active_player_)].name));
    if (phase_ == QStringLiteral("development") &&
        players_[static_cast<std::size_t>(active_player_)].hand.empty()) {
        advanceDevelopment();
        return;
    }
    if (autoPassFeeding())
        return;
    emit stateChanged();
}

void EvolutionGame::playAnimal(int cardIndex)
{
    if (phase_ != QStringLiteral("development") || (!isHumanTurn() && !bot_development_) ||
        transfer_pending_ || cardIndex < 0 ||
        cardIndex >= static_cast<int>(players_[static_cast<std::size_t>(active_player_)].hand.size())) {
        return;
    }

    Player& player = players_[static_cast<std::size_t>(active_player_)];
    Animal animal;
    animal.id = next_animal_id_++;
    animal.card = player.hand[static_cast<std::size_t>(cardIndex)];
    player.hand.erase(player.hand.begin() + cardIndex);
    player.animals.push_back(animal);
    appendLog(QStringLiteral("%1 создал новое животное.")
              .arg(player.name));
    advanceDevelopment();
}

void EvolutionGame::playTrait(int cardIndex, int animalId, int propertyIndex)
{
    if (phase_ != QStringLiteral("development") || (!isHumanTurn() && !bot_development_) ||
        transfer_pending_ || cardIndex < 0 ||
        propertyIndex < 0 || propertyIndex > 1 ||
        cardIndex >= static_cast<int>(players_[static_cast<std::size_t>(active_player_)].hand.size())) {
        return;
    }

    int animalOwner = -1;
    const int animalIndex = findAnimal(animalId, &animalOwner);
    if (animalIndex < 0)
        return;

    Player& player = players_[static_cast<std::size_t>(active_player_)];
    const Card card = player.hand[static_cast<std::size_t>(cardIndex)];
    const QString trait = propertyIndex == 1 ? card.secondaryTrait : card.trait;
    if (trait.isEmpty()) {
        setStatus(QStringLiteral("У этой карты нет второго свойства."));
        return;
    }
    if (trait == QStringLiteral("Сотрудничество") || trait == QStringLiteral("Взаимодействие") ||
        trait == QStringLiteral("Симбиоз")) {
        setStatus(QStringLiteral("Для парного свойства выберите двух животных."));
        return;
    }

    Animal& animal = players_[static_cast<std::size_t>(animalOwner)]
                         .animals[static_cast<std::size_t>(animalIndex)];
    const bool parasite = trait == QStringLiteral("Паразит");
    if ((parasite && animalOwner == active_player_) ||
        (!parasite && animalOwner != active_player_)) {
        setStatus(parasite
            ? QStringLiteral("Паразита можно прикрепить к животному соперника.")
            : QStringLiteral("Свойство можно прикрепить только к своему животному."));
        return;
    }
    if (hasTrait(animal, trait) && trait != QStringLiteral("Жировой запас")) {
        setStatus(QStringLiteral("Это свойство уже есть у выбранного животного."));
        return;
    }
    if ((trait == QStringLiteral("Хищник") && hasTrait(animal, QStringLiteral("Падальщик"))) ||
        (trait == QStringLiteral("Падальщик") && hasTrait(animal, QStringLiteral("Хищник")))) {
        setStatus(QStringLiteral("Хищник и падальщик не могут быть у одного животного."));
        return;
    }

    animal.traits.push_back({card, propertyIndex});
    player.hand.erase(player.hand.begin() + cardIndex);
    appendLog(QStringLiteral("%1 добавил свойство «%2» к животному %3.")
              .arg(player.name, trait).arg(animalId));
    advanceDevelopment();
}

bool EvolutionGame::playPairTrait(int cardIndex, int firstId, int secondId, int propertyIndex)
{
    if (phase_ != QStringLiteral("development") || transfer_pending_ || (!isHumanTurn() && !bot_development_) ||
        cardIndex < 0 || propertyIndex < 0 || propertyIndex > 1 || firstId == secondId ||
        cardIndex >= static_cast<int>(players_[static_cast<std::size_t>(active_player_)].hand.size())) {
        setStatus(QStringLiteral("Выберите двух разных своих животных."));
        return false;
    }
    int firstOwner = -1;
    int secondOwner = -1;
    const int firstIndex = findAnimal(firstId, &firstOwner);
    const int secondIndex = findAnimal(secondId, &secondOwner);
    if (firstIndex < 0 || secondIndex < 0 ||
        firstOwner != active_player_ || secondOwner != active_player_) {
        setStatus(QStringLiteral("Парное свойство можно сыграть только на своих животных."));
        return false;
    }
    if (firstIndex + 1 != secondIndex && secondIndex + 1 != firstIndex) {
        setStatus(QStringLiteral("Парную карту можно положить только между соседними животными."));
        return false;
    }
    Player& player = players_[static_cast<std::size_t>(active_player_)];
    const Card card = player.hand[static_cast<std::size_t>(cardIndex)];
    const QString name = propertyIndex == 1 ? card.secondaryTrait : card.trait;
    if (name != QStringLiteral("Сотрудничество") && name != QStringLiteral("Взаимодействие") &&
        name != QStringLiteral("Симбиоз")) {
        setStatus(QStringLiteral("Это свойство не является парным."));
        return false;
    }
    if (hasPairBetween(firstId, secondId)) {
        setStatus(QStringLiteral("Между этими животными уже лежит парная карта."));
        return false;
    }
    pairs_.push_back({card, propertyIndex, firstId, secondId});
    player.hand.erase(player.hand.begin() + cardIndex);
    appendLog(QStringLiteral("Животные %1 и %2 связаны свойством «%3».")
              .arg(firstId).arg(secondId).arg(name));
    advanceDevelopment();
    return true;
}

void EvolutionGame::passDevelopment()
{
    if (phase_ != QStringLiteral("development") || (!isHumanTurn() && !bot_development_) || transfer_pending_)
        return;

    players_[static_cast<std::size_t>(active_player_)].passedDevelopment = true;
    appendLog(QStringLiteral("%1 завершил развитие.")
              .arg(players_[static_cast<std::size_t>(active_player_)].name));
    advanceDevelopment();
}

void EvolutionGame::feedAnimal(int animalId)
{
    if (phase_ == QStringLiteral("feeding") && feeding_action_done_) {
        setStatus(QStringLiteral("Основное действие уже выполнено. Завершите ход в меню."));
        return;
    }
    if (phase_ != QStringLiteral("feeding") || (!isHumanTurn() && !bot_acting_) || defense_attacker_ >= 0 || !pairOptions().isEmpty() ||
        transfer_pending_ || food_supply_ <= 0) {
        return;
    }

    Player& player = players_[static_cast<std::size_t>(active_player_)];
    int owner = -1;
    const int animalIndex = findAnimal(animalId, &owner);
    if (animalIndex < 0 || owner != active_player_)
        return;

    Animal& animal = player.animals[static_cast<std::size_t>(animalIndex)];
    if (!canReceiveFood(animal)) {
        setStatus(!symbiosisAllowsFood(animal.id)
            ? QStringLiteral("Сначала накормите симбионта.")
            : animal.sleeping
                ? QStringLiteral("Спящее животное не может получать еду.")
                : QStringLiteral("Это животное уже накормлено."));
        return;
    }

    --food_supply_;
    if (isHumanTurn())
        human_took_supply_food_ = true;
    giveFood(animalId, true, true);
    appendLog(QStringLiteral("%1 накормил животное %2. Осталось еды: %3.")
              .arg(player.name).arg(animalId).arg(food_supply_));
    finishFeedingAction();
}

bool EvolutionGame::attackAnimal(int attackerId, int targetId)
{
    if (phase_ != QStringLiteral("feeding") || (!isHumanTurn() && !bot_acting_) || feeding_action_done_ || transfer_pending_ ||
        defense_attacker_ >= 0 || !pairOptions().isEmpty()) {
        setStatus(QStringLiteral("Нападать можно только в свой ход питания."));
        return false;
    }

    int attackerOwner = -1;
    int targetOwner = -1;
    const int attackerIndex = findAnimal(attackerId, &attackerOwner);
    const int targetIndex = findAnimal(targetId, &targetOwner);
    if (attackerIndex < 0 || targetIndex < 0 || attackerOwner != active_player_ ||
        attackerId == targetId) {
        setStatus(QStringLiteral("Выберите другое животное для нападения."));
        return false;
    }
    Animal& attacker = players_[static_cast<std::size_t>(attackerOwner)]
                           .animals[static_cast<std::size_t>(attackerIndex)];
    Animal& target = players_[static_cast<std::size_t>(targetOwner)]
                         .animals[static_cast<std::size_t>(targetIndex)];
    if (!hasTrait(attacker, QStringLiteral("Хищник")) || attacker.predatorUsed ||
        !canReceiveFood(attacker)) {
        setStatus(QStringLiteral("Это животное сейчас не может нападать."));
        return false;
    }
    if (!canAttackTarget(attacker, target)) {
        setStatus(QStringLiteral("Свойства защищают выбранное животное от этого хищника."));
        return false;
    }
    attacker.predatorUsed = true;
    defense_attacker_ = attackerId;
    defense_target_ = targetId;
    defense_original_target_ = targetId;
    defense_fast_used_ = false;
    defense_original_fast_used_ = false;
    defense_redirected_ = false;
    continueAttack();
    return true;
}

void EvolutionGame::continueAttack()
{
    const QVariantMap options = defense();
    const bool fast = options.value(QStringLiteral("fast")).toBool();
    const QVariantList alternatives = options.value(QStringLiteral("alternatives")).toList();
    const QVariantList cards = options.value(QStringLiteral("cards")).toList();
    if (!fast && alternatives.isEmpty() && cards.isEmpty()) {
        finishAttack(true);
        return;
    }
    int owner = -1;
    findAnimal(defense_target_, &owner);
    if (owner >= 0 && players_[static_cast<std::size_t>(owner)].bot) {
        if (!heuristic_bots_) {
            defendBot(owner);
            return;
        }
        if (fast)
            resolveDefense(QStringLiteral("fast"));
        else if (!alternatives.isEmpty())
            resolveDefense(QStringLiteral("mimic"), alternatives.first().toMap().value(QStringLiteral("id")).toInt());
        else
            resolveDefense(QStringLiteral("tail"), cards.first().toMap().value(QStringLiteral("id")).toInt());
        return;
    }
    emit stateChanged();
}

bool EvolutionGame::resolveDefense(const QString& action, int choice)
{
    return resolveDefenseAction(action, choice, nullptr);
}

int EvolutionGame::rollFastDefense()
{
    int rolled = 0;
    return resolveDefenseAction(QStringLiteral("fast"), -1, &rolled) ? rolled : 0;
}

bool EvolutionGame::resolveDefenseAction(const QString& action, int choice, int* rolled)
{
    const QVariantMap options = defense();
    if (options.isEmpty())
        return false;
    const bool fast = options.value(QStringLiteral("fast")).toBool();
    const QVariantList alternatives = options.value(QStringLiteral("alternatives")).toList();
    const QVariantList cards = options.value(QStringLiteral("cards")).toList();
    if (action == QStringLiteral("fast") && fast) {
        defense_fast_used_ = true;
        if (!defense_redirected_)
            defense_original_fast_used_ = true;
        std::random_device randomDevice;
        std::mt19937 generator(randomDevice());
        std::uniform_int_distribution<int> die(1, 6);
        const int roll = die(generator);
        if (rolled)
            *rolled = roll;
        appendLog(QStringLiteral("Быстрое животное %1: бросок %2.").arg(defense_target_).arg(roll));
        if (roll >= 4) {
            if (defense_redirected_) {
                defense_target_ = defense_original_target_;
                defense_fast_used_ = defense_original_fast_used_;
                continueAttack();
            } else {
                defense_attacker_ = -1;
                defense_target_ = -1;
                finishFeedingAction(true);
            }
        } else {
            continueAttack();
        }
        return true;
    }
    if (action == QStringLiteral("mimic") && !fast) {
        const auto valid = std::find_if(alternatives.begin(), alternatives.end(), [choice](const QVariant& item) {
            return item.toMap().value(QStringLiteral("id")).toInt() == choice;
        });
        if (valid != alternatives.end()) {
            int owner = -1;
            const int index = findAnimal(defense_target_, &owner);
            Animal& animal = players_[static_cast<std::size_t>(owner)].animals[static_cast<std::size_t>(index)];
            for (AppliedTrait& trait : animal.traits)
                if (trait.name() == QStringLiteral("Мимикрия"))
                    trait.lastUsedRound = round_;
            defense_target_ = choice;
            defense_redirected_ = true;
            defense_fast_used_ = false;
            continueAttack();
            return true;
        }
    }
    if (action == QStringLiteral("tail") && !fast) {
        const auto valid = std::find_if(cards.begin(), cards.end(), [choice](const QVariant& item) {
            return item.toMap().value(QStringLiteral("id")).toInt() == choice;
        });
        if (valid != cards.end()) {
            finishAttack(false, choice);
            return true;
        }
    }
    if (action == QStringLiteral("accept") && !fast && alternatives.isEmpty()) {
        finishAttack(true);
        return true;
    }
    setStatus(QStringLiteral("Выберите доступную защиту."));
    return false;
}

void EvolutionGame::finishAttack(bool eaten, int discardedCard)
{
    const int attackerId = defense_attacker_;
    const int targetId = defense_target_;
    int attackerOwner = -1;
    int targetOwner = -1;
    const int attackerIndex = findAnimal(attackerId, &attackerOwner);
    const int targetIndex = findAnimal(targetId, &targetOwner);
    Animal& attacker = players_[static_cast<std::size_t>(attackerOwner)].animals[static_cast<std::size_t>(attackerIndex)];
    Animal& target = players_[static_cast<std::size_t>(targetOwner)].animals[static_cast<std::size_t>(targetIndex)];
    if (eaten) {
        attacker.poisoned = attacker.poisoned || hasTrait(target, QStringLiteral("Ядовитое"));
        Player& owner = players_[static_cast<std::size_t>(targetOwner)];
        owner.discard.push_back(target.card);
        for (const AppliedTrait& trait : target.traits)
            owner.discard.push_back(trait.card);
        removePairsForAnimal(targetId);
        players_[static_cast<std::size_t>(targetOwner)].animals.erase(
            players_[static_cast<std::size_t>(targetOwner)].animals.begin() + targetIndex);
    } else {
        Player& owner = players_[static_cast<std::size_t>(targetOwner)];
        for (const AppliedTrait& trait : target.traits)
            if (trait.card.id == discardedCard)
                owner.discard.push_back(trait.card);
        for (const PairTrait& pair : pairs_)
            if (pair.card.id == discardedCard)
                owner.discard.push_back(pair.card);
        target.traits.erase(std::remove_if(target.traits.begin(), target.traits.end(),
            [discardedCard](const AppliedTrait& trait) { return trait.card.id == discardedCard; }), target.traits.end());
        pairs_.erase(std::remove_if(pairs_.begin(), pairs_.end(),
            [discardedCard](const PairTrait& pair) { return pair.card.id == discardedCard; }), pairs_.end());
    }
    defense_attacker_ = -1;
    defense_target_ = -1;
    giveFood(attackerId, false, false);
    if (eaten)
        giveFood(attackerId, false, false);
    bool scavengerFed = false;
    for (int step = 0; eaten && step < playerCount() && !scavengerFed; ++step) {
        Player& player = players_[static_cast<std::size_t>((attackerOwner + step) % playerCount())];
        for (Animal& animal : player.animals) {
            if (hasTrait(animal, QStringLiteral("Падальщик")) && canReceiveFood(animal)) {
                giveFood(animal.id, false, false);
                scavengerFed = true;
                break;
            }
        }
    }
    appendLog(eaten
        ? QStringLiteral("Животное %1 съело животное %2.").arg(attackerId).arg(targetId)
        : QStringLiteral("Животное %1 отбросило свойство и спаслось.").arg(targetId));
    finishFeedingAction(true);
}

bool EvolutionGame::activateTrait(int animalId, int cardId)
{
    if (human_took_supply_food_ && isHumanTurn()) {
        setStatus(QStringLiteral("Свойства можно применять только до взятия еды из кормовой базы."));
        return false;
    }
    int owner = -1;
    const int index = findAnimal(animalId, &owner);
    if (index < 0 || owner != active_player_ || phase_ != QStringLiteral("feeding") ||
        (!isHumanTurn() && !bot_acting_) || transfer_pending_ || defense_attacker_ >= 0 || !pairOptions().isEmpty()) {
        setStatus(QStringLiteral("Свойство нельзя использовать сейчас."));
        return false;
    }
    Animal& animal = players_[static_cast<std::size_t>(owner)].animals[static_cast<std::size_t>(index)];
    for (AppliedTrait& trait : animal.traits) {
        if (trait.card.id != cardId)
            continue;
        if (!canActivateTrait(animal, trait, owner)) {
            setStatus(QStringLiteral("Это свойство сейчас недоступно."));
            return false;
        }
        if (trait.name() == QStringLiteral("Топотун")) {
            --food_supply_;
            trait.lastUsedTurn = feeding_turn_;
            feeding_turn_changed_ = true;
            setStatus(QStringLiteral("Топотун убрал светлую фишку еды."));
            if (!bot_acting_)
                scheduleAutoPassFeeding();
            return true;
        }
        if (trait.name() == QStringLiteral("Спячка")) {
            animal.sleeping = true;
            trait.lastUsedRound = round_;
            feeding_turn_changed_ = true;
            setStatus(QStringLiteral("Животное впало в спячку."));
            if (!bot_acting_)
                scheduleAutoPassFeeding();
            return true;
        }
        if (trait.name() == QStringLiteral("Жировой запас"))
            return useFat(animalId, 1);
    }
    setStatus(QStringLiteral("Свойство не найдено."));
    return false;
}

bool EvolutionGame::useFat(int animalId, int count)
{
    int owner = -1;
    const int index = findAnimal(animalId, &owner);
    if (index < 0 || owner != active_player_ || phase_ != QStringLiteral("feeding") ||
        (!isHumanTurn() && !bot_acting_) || transfer_pending_ || defense_attacker_ >= 0 ||
        feeding_action_done_ || !pairOptions().isEmpty()) {
        setStatus(QStringLiteral("Жировой запас нельзя использовать сейчас."));
        return false;
    }
    Animal& animal = players_[static_cast<std::size_t>(owner)].animals[static_cast<std::size_t>(index)];
    const int stored = static_cast<int>(std::count_if(animal.traits.begin(), animal.traits.end(),
        [](const AppliedTrait& trait) { return trait.name() == QStringLiteral("Жировой запас") && trait.fatStored; }));
    if (count < 1 || count > stored || count > animalNeed(animal) - animal.food || animal.sleeping) {
        setStatus(QStringLiteral("Выберите допустимое количество фишек жирового запаса."));
        return false;
    }
    for (AppliedTrait& fat : animal.traits) {
        if (count > 0 && fat.name() == QStringLiteral("Жировой запас") && fat.fatStored) {
            const QVariantList before = hasBotActionListener() ? players() : QVariantList();
            fat.fatStored = false;
            ++animal.food;
            --count;
            emitBotFoodAction(before, animalId, false, false, animalId);
        }
    }
    appendLog(QStringLiteral("Животное %1 использовало жировой запас.").arg(animalId));
    finishFeedingAction();
    return true;
}

bool EvolutionGame::stealFood(int animalId, int targetId, bool lightFood)
{
    if (human_took_supply_food_ && isHumanTurn()) {
        setStatus(QStringLiteral("Свойства можно применять только до взятия еды из кормовой базы."));
        return false;
    }
    int owner = -1;
    int targetOwner = -1;
    const int index = findAnimal(animalId, &owner);
    const int targetIndex = findAnimal(targetId, &targetOwner);
    if (phase_ != QStringLiteral("feeding") || transfer_pending_ || (!isHumanTurn() && !bot_acting_) || defense_attacker_ >= 0 ||
        !pairOptions().isEmpty() ||
        index < 0 || targetIndex < 0 || owner != active_player_ || animalId == targetId) {
        setStatus(QStringLiteral("Выберите другое животное с доступной едой."));
        return false;
    }

    Animal& pirate = players_[static_cast<std::size_t>(owner)].animals[static_cast<std::size_t>(index)];
    Animal& target = players_[static_cast<std::size_t>(targetOwner)].animals[static_cast<std::size_t>(targetIndex)];
    auto trait = std::find_if(pirate.traits.begin(), pirate.traits.end(),
        [](const AppliedTrait& item) { return item.name() == QStringLiteral("Пиратство"); });
    const int available = lightFood ? target.lightFood : target.food - target.lightFood;
    if (trait == pirate.traits.end() || trait->lastUsedRound == round_ || !canReceiveFood(pirate) ||
        isFed(target) || available <= 0) {
        setStatus(QStringLiteral("Эту фишку нельзя забрать."));
        return false;
    }
    const QVariantList before = hasBotActionListener() ? players() : QVariantList();
    --target.food;
    if (lightFood)
        --target.lightFood;
    trait->lastUsedRound = round_;
    giveFood(animalId, lightFood, false, targetId, before);
    feeding_turn_changed_ = true;
    setStatus(QStringLiteral("Животное %1 использовало пиратство.").arg(animalId));
    appendLog(status_);
    processPairEffects();
    if (!bot_acting_)
        scheduleAutoPassFeeding();
    return true;
}

void EvolutionGame::passFeeding()
{
    if (phase_ != QStringLiteral("feeding") || (!isHumanTurn() && !bot_acting_) || transfer_pending_ || defense_attacker_ >= 0 ||
        !pairOptions().isEmpty())
        return;

    if (!feeding_action_done_ && food_supply_ > 0 && activePlayerHungry()) {
        setStatus(QStringLiteral("Сначала накормите одно из голодных животных."));
        return;
    }

    endFeedingTurn();
}

void EvolutionGame::endFeedingTurn()
{
    consecutive_passes_ = feeding_turn_changed_ ? 0 : consecutive_passes_ + 1;
    appendLog(feeding_turn_changed_
              ? QStringLiteral("%1 завершил ход питания.").arg(players_[static_cast<std::size_t>(active_player_)].name)
              : QStringLiteral("%1 пропустил кормление.").arg(players_[static_cast<std::size_t>(active_player_)].name));
    advanceFeeding();
}

void EvolutionGame::nextRound()
{
    if (phase_ != QStringLiteral("result") || game_finished_)
        return;

    ++round_;
    first_player_ = (first_player_ + 1) % playerCount();
    active_player_ = first_player_;
    final_round_ = deck_.empty();
    consecutive_passes_ = 0;
    feeding_action_done_ = false;
    human_took_supply_food_ = false;
    feeding_turn_changed_ = false;
    food_supply_ = 0;
    food_roll_.clear();
    for (Player& player : players_) {
        player.passedDevelopment = false;
        for (Animal& animal : player.animals) {
            animal.food = 0;
            animal.lightFood = 0;
            animal.predatorUsed = false;
            animal.poisoned = false;
            animal.sleeping = false;
        }
    }

    phase_ = QStringLiteral("development");
    status_ = QStringLiteral("Раунд %1. Разыграйте карты как животных или свойства.").arg(round_);
    appendLog(QStringLiteral("Начат раунд %1.").arg(round_));
    if (players_[static_cast<std::size_t>(active_player_)].bot)
        playBotDevelopment();
    else
        prepareHumanTurn(QStringLiteral("development"));
}

void EvolutionGame::resetGame()
{
    if (!game_finished_)
        return;
    phase_ = QStringLiteral("menu");
    game_finished_ = false;
    emit stateChanged();
}

void EvolutionGame::createDeck(int playerCountValue)
{
    deck_.clear();
    const int divisor = playerCountValue == 2 ? 2 : 1;
    int predatorCount = 0;
    int fatReserveCount = 0;
    for (const auto& entry : traitCounts) {
        for (int i = 0; i < entry.count / divisor; ++i) {
            Card card;
            card.id = next_card_id_++;
            card.trait = entry.trait;
            if (entry.doubleSided) {
                if (i < entry.count / divisor / 2) {
                    card.secondaryTrait = QStringLiteral("Хищник");
                    ++predatorCount;
                } else {
                    card.secondaryTrait = QStringLiteral("Жировой запас");
                    ++fatReserveCount;
                }
            }
            deck_.push_back(card);
        }
    }

    std::random_device randomDevice;
    std::mt19937 generator(randomDevice());
    std::shuffle(deck_.begin(), deck_.end(), generator);

    appendLog(QStringLiteral("Сформирована колода: %1 карты; вторые свойства — %2 «Хищник» и %3 «Жировой запас».")
              .arg(static_cast<int>(deck_.size()))
              .arg(predatorCount)
              .arg(fatReserveCount));
}

void EvolutionGame::drawCards(Player& player, int count)
{
    for (int i = 0; i < count && !deck_.empty(); ++i) {
        player.hand.push_back(deck_.back());
        deck_.pop_back();
    }
}

void EvolutionGame::appendLog(const QString& message)
{
    testLog_.append(message);
    while (testLog_.size() > 8)
        testLog_.removeFirst();
}

void EvolutionGame::setStatus(const QString& message)
{
    status_ = message;
    emit stateChanged();
}

void EvolutionGame::advanceDevelopment()
{
    bot_development_ = false;
    if (!pending_bot_action_.isEmpty()) {
        const QVariantMap action = pending_bot_action_;
        pending_bot_action_.clear();
        emit botAction(action);
    }
    for (Player& player : players_) {
        if (!player.passedDevelopment && player.hand.empty()) {
            player.passedDevelopment = true;
            appendLog(QStringLiteral("%1: карт нет, пас автоматически.").arg(player.name));
        }
    }
    if (std::all_of(players_.begin(), players_.end(),
                    [](const Player& player) { return player.passedDevelopment; })) {
        beginFeeding();
        return;
    }

    for (int step = 1; step <= playerCount(); ++step) {
        const int candidate = (active_player_ + step) % playerCount();
        Player& player = players_[static_cast<std::size_t>(candidate)];
        if (player.passedDevelopment)
            continue;

        active_player_ = candidate;
        if (player.bot) {
            playBotDevelopment();
            return;
        }
        prepareHumanTurn(QStringLiteral("development"));
        return;
    }
}

void EvolutionGame::playHeuristicDevelopment()
{
    Player& player = players_[static_cast<std::size_t>(active_player_)];
    if (player.hand.empty()) {
        player.passedDevelopment = true;
        appendLog(QStringLiteral("%1 завершил развитие.").arg(player.name));
        advanceDevelopment();
        return;
    }

    const bool notify = hasBotActionListener();
    const QVariantList before = notify ? players() : QVariantList();
    Card playedCard;
    int playedProperty = 0;
    int targetAnimal = -1;
    int secondAnimal = -1;
    QString kind;
    bool played = false;
    for (std::size_t cardIndex = 0; cardIndex < player.hand.size() && !played; ++cardIndex) {
        const Card card = player.hand[cardIndex];
        for (int property = 0; property < 2 && !played; ++property) {
            const QString name = property == 0 ? card.trait : card.secondaryTrait;
            if (name.isEmpty())
                continue;
            if (name == QStringLiteral("Паразит")) {
                for (int p = 0; p < playerCount() && !played; ++p) {
                    if (p == active_player_)
                        continue;
                    for (Animal& animal : players_[static_cast<std::size_t>(p)].animals) {
                        if (!hasTrait(animal, name)) {
                            animal.traits.push_back({card, property});
                            targetAnimal = animal.id;
                            kind = QStringLiteral("trait");
                            played = true;
                            break;
                        }
                    }
                }
            } else if (name == QStringLiteral("Сотрудничество") || name == QStringLiteral("Взаимодействие") ||
                       name == QStringLiteral("Симбиоз")) {
                for (std::size_t a = 0; a + 1 < player.animals.size() && !played; ++a) {
                    const int first = player.animals[a].id;
                    const int second = player.animals[a + 1].id;
                    if (!hasPairBetween(first, second)) {
                        pairs_.push_back({card, property, first, second});
                        targetAnimal = first;
                        secondAnimal = second;
                        kind = QStringLiteral("pair");
                        played = true;
                    }
                }
            } else {
                for (Animal& animal : player.animals) {
                    if (animal.traits.size() >= 3 ||
                        (hasTrait(animal, name) && name != QStringLiteral("Жировой запас")) ||
                        (name == QStringLiteral("Падальщик") && hasTrait(animal, QStringLiteral("Хищник"))) ||
                        (name == QStringLiteral("Хищник") && hasTrait(animal, QStringLiteral("Падальщик"))))
                        continue;
                    animal.traits.push_back({card, property});
                    targetAnimal = animal.id;
                    kind = QStringLiteral("trait");
                    played = true;
                    break;
                }
            }
            if (played) {
                playedCard = card;
                playedProperty = property;
                player.hand.erase(player.hand.begin() + static_cast<std::ptrdiff_t>(cardIndex));
                appendLog(QStringLiteral("%1 добавил свойство «%2».").arg(player.name, name));
            }
        }
    }
    if (!played) {
        Animal animal;
        animal.id = next_animal_id_++;
        animal.card = player.hand.front();
        playedCard = animal.card;
        targetAnimal = animal.id;
        kind = QStringLiteral("animal");
        player.animals.push_back(animal);
        player.hand.erase(player.hand.begin());
        appendLog(QStringLiteral("%1 создал животное.").arg(player.name));
    }
    if (notify) {
        QVariantMap action;
        action.insert(QStringLiteral("kind"), kind);
        action.insert(QStringLiteral("player"), active_player_);
        action.insert(QStringLiteral("target"), targetAnimal);
        action.insert(QStringLiteral("second"), secondAnimal);
        action.insert(QStringLiteral("propertyIndex"), playedProperty);
        if (kind != QStringLiteral("animal")) {
            QVariantMap card;
            card.insert(QStringLiteral("id"), playedCard.id);
            card.insert(QStringLiteral("trait"), playedCard.trait);
            card.insert(QStringLiteral("secondaryTrait"), playedCard.secondaryTrait);
            action.insert(QStringLiteral("card"), card);
        }
        action.insert(QStringLiteral("beforePlayers"), before);
        emit botAction(action);
    }
    advanceDevelopment();
}

void EvolutionGame::beginFeeding()
{
    food_supply_ = 0;
    food_roll_.clear();
    phase_ = QStringLiteral("roll");
    consecutive_passes_ = 0;
    feeding_action_done_ = false;
    human_took_supply_food_ = false;
    feeding_turn_changed_ = false;
    ++feeding_turn_;
    active_player_ = first_player_;
    status_ = QStringLiteral("Бросьте кубики для определения кормовой базы.");
    emit stateChanged();
}

bool EvolutionGame::rollFood()
{
    if (phase_ != QStringLiteral("roll") || !food_roll_.isEmpty())
        return false;
    const int diceCount = playerCount() == 2 ? 1 : 2;
    const int modifier = playerCount() == 3 ? 0 : 2;
    std::random_device randomDevice;
    std::mt19937 generator(randomDevice());
    std::uniform_int_distribution<int> die(1, 6);
    QStringList rolls;
    int total = modifier;
    for (int i = 0; i < diceCount; ++i) {
        const int value = die(generator);
        total += value;
        rolls.append(QString::number(value));
    }

    food_supply_ = total;
    food_roll_ = rolls.join(QStringLiteral(" + ")) +
        (modifier ? QStringLiteral(" + 2") : QString());
    status_ = QStringLiteral("Кормовая база: %1.").arg(food_supply_);
    appendLog(QStringLiteral("Кормовая база: %1 еды (бросок %2).")
              .arg(food_supply_).arg(food_roll_));
    emit stateChanged();
    return true;
}

bool EvolutionGame::finishFoodRoll()
{
    if (phase_ != QStringLiteral("roll") || food_roll_.isEmpty())
        return false;
    phase_ = QStringLiteral("feeding");
    status_ = QStringLiteral("Кормовая база: %1. Нажмите на своё голодное животное, чтобы накормить его.")
                  .arg(food_supply_);
    if (players_[static_cast<std::size_t>(active_player_)].bot)
        playBotFeeding();
    else if (!autoPassFeeding())
        prepareHumanTurn(QStringLiteral("feeding"));
    return true;
}

void EvolutionGame::advanceFeeding()
{
    food_events_.clear();
    if (consecutive_passes_ >= playerCount()) {
        finishRound();
        return;
    }

    const int previousPlayer = active_player_;
    for (int step = 1; step <= playerCount(); ++step) {
        const int candidate = (previousPlayer + step) % playerCount();
        Player& player = players_[static_cast<std::size_t>(candidate)];
        active_player_ = candidate;
        ++feeding_turn_;
        feeding_action_done_ = false;
        human_took_supply_food_ = false;
        feeding_turn_changed_ = false;
        if (player.bot) {
            playBotFeeding();
            return;
        }
        if (!hasFeedingAction()) {
            ++consecutive_passes_;
            appendLog(QStringLiteral("%1: нет доступных действий, пас автоматически.").arg(player.name));
            if (consecutive_passes_ >= playerCount()) {
                finishRound();
                return;
            }
            continue;
        }
        prepareHumanTurn(QStringLiteral("feeding"));
        return;
    }
}

void EvolutionGame::playBotDevelopment()
{
    if (heuristic_bots_) {
        playHeuristicDevelopment();
        return;
    }
    const int playerIndex = active_player_;
    const auto actions = EvolutionBot::developmentActions(*this);
    const int selected = EvolutionBot::choose(*this, playerIndex, actions);
    if (selected < 0) {
        playHeuristicDevelopment();
        return;
    }
    const evolution_bot::Action& action = actions[static_cast<std::size_t>(selected)];
    pending_bot_action_.clear();
    if (action.kind != evolution_bot::DevelopmentPass && hasBotActionListener()) {
        const Card& played = players_[static_cast<std::size_t>(playerIndex)].hand[static_cast<std::size_t>(action.card)];
        QVariantMap event;
        event.insert(QStringLiteral("kind"), QString::fromLatin1(EvolutionBot::kindName(action.kind)));
        event.insert(QStringLiteral("player"), playerIndex);
        event.insert(QStringLiteral("target"), action.kind == evolution_bot::Animal ? next_animal_id_ : action.first);
        event.insert(QStringLiteral("second"), action.second);
        event.insert(QStringLiteral("propertyIndex"), action.property);
        if (action.kind != evolution_bot::Animal) {
            QVariantMap card;
            card.insert(QStringLiteral("id"), played.id);
            card.insert(QStringLiteral("trait"), played.trait);
            card.insert(QStringLiteral("secondaryTrait"), played.secondaryTrait);
            event.insert(QStringLiteral("card"), card);
        }
        event.insert(QStringLiteral("beforePlayers"), players());
        pending_bot_action_ = event;
    }
    bot_development_ = true;
    const bool applied = EvolutionBot::apply(*this, action);
    bot_development_ = false;
    if (!applied) {
        pending_bot_action_.clear();
        if (phase_ == QStringLiteral("development") && active_player_ == playerIndex)
            playHeuristicDevelopment();
    }
}

void EvolutionGame::playBotFeeding()
{
    if (heuristic_bots_) {
        playHeuristicFeeding();
        return;
    }
    const int playerIndex = active_player_;
    const int turn = feeding_turn_;
    const bool previousBotActing = bot_acting_;
    bot_acting_ = true;
    for (int step = 0; step < 64; ++step) {
        if (active_player_ != playerIndex || feeding_turn_ != turn ||
            phase_ != QStringLiteral("feeding") || defense_attacker_ >= 0 ||
            transfer_pending_ || !pairOptions().isEmpty())
            break;
        const auto actions = EvolutionBot::feedingActions(*this);
        const int selected = EvolutionBot::choose(*this, playerIndex, actions);
        if (selected < 0 || !EvolutionBot::apply(*this, actions[static_cast<std::size_t>(selected)])) {
            if (active_player_ == playerIndex && feeding_turn_ == turn && phase_ == QStringLiteral("feeding"))
                playHeuristicFeeding();
            break;
        }
    }
    if (active_player_ == playerIndex && feeding_turn_ == turn &&
        phase_ == QStringLiteral("feeding") && defense_attacker_ < 0)
        passFeeding();
    bot_acting_ = previousBotActing;
}

void EvolutionGame::defendBot(int owner)
{
    const auto actions = EvolutionBot::defenseActions(*this);
    const int selected = EvolutionBot::choose(*this, owner, actions);
    if (selected >= 0 && EvolutionBot::apply(*this, actions[static_cast<std::size_t>(selected)]))
        return;
    const QVariantMap options = defense();
    const QVariantList alternatives = options.value(QStringLiteral("alternatives")).toList();
    const QVariantList cards = options.value(QStringLiteral("cards")).toList();
    if (options.value(QStringLiteral("fast")).toBool())
        resolveDefense(QStringLiteral("fast"));
    else if (!alternatives.isEmpty())
        resolveDefense(QStringLiteral("mimic"), alternatives.first().toMap().value(QStringLiteral("id")).toInt());
    else if (!cards.isEmpty())
        resolveDefense(QStringLiteral("tail"), cards.first().toMap().value(QStringLiteral("id")).toInt());
    else
        resolveDefense(QStringLiteral("accept"));
}

void EvolutionGame::playHeuristicFeeding()
{
    const int playerIndex = active_player_;
    const int turn = feeding_turn_;
    const bool previousBotActing = bot_acting_;
    bot_acting_ = true;
    if (!feeding_action_done_) {
        std::vector<int> animals;
        for (const Animal& animal : players_[static_cast<std::size_t>(playerIndex)].animals)
            animals.push_back(animal.id);

        for (int id : animals) {
            const int index = findAnimal(id);
            if (index < 0)
                continue;
            const Animal& animal = players_[static_cast<std::size_t>(playerIndex)].animals[static_cast<std::size_t>(index)];
            if (!hasTrait(animal, QStringLiteral("Пиратство")) || !canReceiveFood(animal))
                continue;
            int targetId = -1;
            bool light = false;
            for (int p = 0; p < playerCount() && targetId < 0; ++p) {
                for (const Animal& target : players_[static_cast<std::size_t>(p)].animals) {
                    if (target.id != id && target.food > 0 && !isFed(target)) {
                        targetId = target.id;
                        light = target.lightFood > 0;
                        break;
                    }
                }
            }
            if (targetId >= 0)
                stealFood(id, targetId, light);
            if (active_player_ != playerIndex || feeding_turn_ != turn) {
                bot_acting_ = previousBotActing;
                return;
            }
        }

        if (food_supply_ > 0 && !activePlayerHungry()) {
            for (int id : animals) {
                const int index = findAnimal(id);
                if (index < 0)
                    continue;
                const Animal& animal = players_[static_cast<std::size_t>(playerIndex)].animals[static_cast<std::size_t>(index)];
                for (const AppliedTrait& trait : animal.traits) {
                    if (trait.name() == QStringLiteral("Топотун") && canActivateTrait(animal, trait, playerIndex)) {
                        activateTrait(id, trait.card.id);
                        break;
                    }
                }
            }
        }
        if (!feeding_action_done_) {
            for (int id : animals) {
                const int index = findAnimal(id);
                if (index < 0)
                    continue;
                const Animal& animal = players_[static_cast<std::size_t>(playerIndex)].animals[static_cast<std::size_t>(index)];
                if (hasTrait(animal, QStringLiteral("Хищник")) && !animal.predatorUsed && canReceiveFood(animal)) {
                    int target = -1;
                    for (int p = 0; p < playerCount() && target < 0; ++p) {
                        if (p == playerIndex)
                            continue;
                        for (const Animal& prey : players_[static_cast<std::size_t>(p)].animals)
                            if (canAttackTarget(animal, prey)) { target = prey.id; break; }
                    }
                    if (target >= 0 && attackAnimal(id, target))
                        break;
                }
            }
        }
        if (active_player_ != playerIndex || feeding_turn_ != turn) {
            bot_acting_ = previousBotActing;
            return;
        }
        if (!feeding_action_done_ && defense_attacker_ < 0 && food_supply_ > 0) {
            for (int id : animals) {
                const int index = findAnimal(id);
                if (index >= 0 && canReceiveFood(players_[static_cast<std::size_t>(playerIndex)].animals[static_cast<std::size_t>(index)])) {
                    feedAnimal(id);
                    break;
                }
            }
        }
        if (!feeding_action_done_ && defense_attacker_ < 0 && food_supply_ == 0) {
            for (int id : animals) {
                const int index = findAnimal(id);
                if (index < 0)
                    continue;
                const Animal& animal = players_[static_cast<std::size_t>(playerIndex)].animals[static_cast<std::size_t>(index)];
                const int stored = static_cast<int>(std::count_if(animal.traits.begin(), animal.traits.end(),
                    [](const AppliedTrait& trait) { return trait.name() == QStringLiteral("Жировой запас") && trait.fatStored; }));
                const int count = std::min(stored, animalNeed(animal) - animal.food);
                if (count > 0 && useFat(id, count))
                    break;
            }
        }
        if (food_supply_ == 0 && defense_attacker_ < 0) {
            for (int id : animals) {
                const int index = findAnimal(id);
                if (index < 0)
                    continue;
                const Animal& animal = players_[static_cast<std::size_t>(playerIndex)].animals[static_cast<std::size_t>(index)];
                if (isFed(animal))
                    continue;
                for (const AppliedTrait& trait : animal.traits) {
                    if (trait.name() == QStringLiteral("Спячка") && canActivateTrait(animal, trait, playerIndex)) {
                        activateTrait(id, trait.card.id);
                        break;
                    }
                }
            }
        }
    }
    if (active_player_ == playerIndex && feeding_turn_ == turn &&
        phase_ == QStringLiteral("feeding") && defense_attacker_ < 0)
        passFeeding();
    bot_acting_ = previousBotActing;
}

void EvolutionGame::finishRound()
{
    std::vector<int> dead;
    for (const Player& player : players_)
        for (const Animal& animal : player.animals)
            if (!isFed(animal) || animal.poisoned)
                dead.push_back(animal.id);
    pairs_.erase(std::remove_if(pairs_.begin(), pairs_.end(), [this, &dead](const PairTrait& pair) {
        if (std::find(dead.begin(), dead.end(), pair.firstId) == dead.end() &&
            std::find(dead.begin(), dead.end(), pair.secondId) == dead.end())
            return false;
        int owner = -1;
        if (findAnimal(pair.firstId, &owner) >= 0)
            players_[static_cast<std::size_t>(owner)].discard.push_back(pair.card);
        return true;
    }), pairs_.end());
    std::vector<int> cardsToDraw;
    cardsToDraw.reserve(players_.size());
    for (Player& player : players_) {
        std::vector<Animal> survivors;
        int roundPoints = 0;
        for (const Animal& animal : player.animals) {
            if (!isFed(animal) || animal.poisoned) {
                player.discard.push_back(animal.card);
                for (const AppliedTrait& trait : animal.traits)
                    player.discard.push_back(trait.card);
                appendLog(QStringLiteral("%1: животное %2 вымерло.")
                          .arg(player.name).arg(animal.id));
                continue;
            }

            int points = 2;
            for (const AppliedTrait& applied : animal.traits) {
                const QString trait = applied.name();
                ++points;
                if (trait == QStringLiteral("Большой") ||
                    trait == QStringLiteral("Хищник")) {
                    ++points;
                } else if (trait == QStringLiteral("Паразит")) {
                    points += 2;
                }
            }
            roundPoints += points;
            survivors.push_back(animal);
        }

        player.animals.swap(survivors);
        player.score = roundPoints;
        cardsToDraw.push_back(player.animals.empty() && player.hand.empty()
            ? 6 : static_cast<int>(player.animals.size()) + 1);
        appendLog(QStringLiteral("%1: выживших животных %2, очков %3.")
                  .arg(player.name).arg(static_cast<int>(player.animals.size())).arg(roundPoints));
        player.passedDevelopment = false;
    }

    for (const PairTrait& pair : pairs_) {
        int owner = -1;
        if (findAnimal(pair.firstId, &owner) >= 0)
            ++players_[static_cast<std::size_t>(owner)].score;
    }

    if (!final_round_) {
        bool dealt = true;
        while (dealt && !deck_.empty()) {
            dealt = false;
            for (int step = 0; step < playerCount() && !deck_.empty(); ++step) {
                const int index = (first_player_ + step) % playerCount();
                if (cardsToDraw[static_cast<std::size_t>(index)] > 0) {
                    drawCards(players_[static_cast<std::size_t>(index)], 1);
                    --cardsToDraw[static_cast<std::size_t>(index)];
                    dealt = true;
                }
            }
        }
    }

    phase_ = QStringLiteral("result");
    game_finished_ = final_round_;
    transfer_pending_ = false;
    status_ = game_finished_
        ? QStringLiteral("Игра завершена. Подсчитаны итоговые очки.")
        : QStringLiteral("Раунд %1 завершён. Выжившие животные и свойства принесли очки.").arg(round_);
    appendLog(status_);
    emit stateChanged();
}

int EvolutionGame::animalNeed(const Animal& animal) const
{
    int need = 1;
    if (hasTrait(animal, QStringLiteral("Большой")))
        ++need;
    if (hasTrait(animal, QStringLiteral("Паразит")))
        need += 2;
    if (hasTrait(animal, QStringLiteral("Хищник")))
        ++need;
    return need;
}

bool EvolutionGame::isFed(const Animal& animal) const
{
    return animal.sleeping || animal.food >= animalNeed(animal);
}

bool EvolutionGame::canReceiveFood(const Animal& animal) const
{
    if (animal.sleeping || !symbiosisAllowsFood(animal.id))
        return false;
    if (!isFed(animal))
        return true;
    return std::any_of(animal.traits.begin(), animal.traits.end(),
                       [](const AppliedTrait& trait) {
                           return trait.name() == QStringLiteral("Жировой запас") && !trait.fatStored;
                       });
}

bool EvolutionGame::addFood(Animal& animal, bool light)
{
    if (!isFed(animal)) {
        ++animal.food;
        if (light)
            ++animal.lightFood;
        return true;
    }
    for (AppliedTrait& trait : animal.traits) {
        if (trait.name() == QStringLiteral("Жировой запас") && !trait.fatStored) {
            trait.fatStored = true;
            return true;
        }
    }
    return false;
}

bool EvolutionGame::symbiosisAllowsFood(int animalId) const
{
    for (const PairTrait& pair : pairs_) {
        if (pair.name() != QStringLiteral("Симбиоз") || pair.secondId != animalId)
            continue;
        int owner = -1;
        const int index = findAnimal(pair.firstId, &owner);
        if (index >= 0 && !isFed(players_[static_cast<std::size_t>(owner)].animals[static_cast<std::size_t>(index)]))
            return false;
    }
    return true;
}

bool EvolutionGame::hasPairBetween(int firstId, int secondId) const
{
    return std::any_of(pairs_.begin(), pairs_.end(), [firstId, secondId](const PairTrait& pair) {
        return (pair.firstId == firstId && pair.secondId == secondId) ||
               (pair.firstId == secondId && pair.secondId == firstId);
    });
}

bool EvolutionGame::hasBotActionListener() const
{
    return active_player_ >= 0 && active_player_ < playerCount() &&
        players_[static_cast<std::size_t>(active_player_)].bot &&
        isSignalConnected(QMetaMethod::fromSignal(&EvolutionGame::botAction));
}

void EvolutionGame::emitBotFoodAction(const QVariantList& before, int animalId, bool light,
                                      bool fromSupply, int sourceAnimal)
{
    if (before.isEmpty())
        return;
    QVariantMap action;
    action.insert(QStringLiteral("kind"), QStringLiteral("food"));
    action.insert(QStringLiteral("player"), active_player_);
    action.insert(QStringLiteral("target"), animalId);
    action.insert(QStringLiteral("source"), sourceAnimal);
    action.insert(QStringLiteral("light"), light);
    action.insert(QStringLiteral("fromSupply"), fromSupply);
    action.insert(QStringLiteral("beforePlayers"), before);
    emit botAction(action);
}

bool EvolutionGame::giveFood(int animalId, bool light, bool fromSupply, int sourceAnimal,
                             const QVariantList& before)
{
    int owner = -1;
    const int index = findAnimal(animalId, &owner);
    if (index < 0)
        return false;
    Animal& animal = players_[static_cast<std::size_t>(owner)].animals[static_cast<std::size_t>(index)];
    if (!canReceiveFood(animal))
        return false;
    const QVariantList snapshot = !before.isEmpty() ? before :
                                  hasBotActionListener() ? players() : QVariantList();
    if (!addFood(animal, light))
        return false;
    food_events_.push_back({animalId, fromSupply});
    emitBotFoodAction(snapshot, animalId, light, fromSupply, sourceAnimal);
    return true;
}

void EvolutionGame::removePairsForAnimal(int animalId)
{
    pairs_.erase(std::remove_if(pairs_.begin(), pairs_.end(), [this, animalId](const PairTrait& pair) {
        if (pair.firstId != animalId && pair.secondId != animalId)
            return false;
        int owner = -1;
        if (findAnimal(pair.firstId, &owner) >= 0)
            players_[static_cast<std::size_t>(owner)].discard.push_back(pair.card);
        return true;
    }), pairs_.end());
}

bool EvolutionGame::canActivateTrait(const Animal& animal, const AppliedTrait& trait, int owner) const
{
    if (owner != active_player_ || phase_ != QStringLiteral("feeding") ||
        (human_took_supply_food_ && isHumanTurn()) ||
        transfer_pending_ || (!isHumanTurn() && !bot_acting_) || defense_attacker_ >= 0 || !pairOptions().isEmpty())
        return false;
    if (trait.name() == QStringLiteral("Топотун"))
        return food_supply_ > 0 && trait.lastUsedTurn != feeding_turn_;
    if (trait.name() == QStringLiteral("Жировой запас"))
        return !feeding_action_done_ && trait.fatStored && !isFed(animal);
    if (trait.name() == QStringLiteral("Спячка"))
        return !animal.sleeping && !final_round_ && trait.lastUsedRound != round_ - 1;
    if (trait.name() == QStringLiteral("Пиратство") && canReceiveFood(animal) &&
        trait.lastUsedRound != round_) {
        for (const Player& player : players_)
            for (const Animal& target : player.animals)
                if (target.id != animal.id && target.food > 0 && !isFed(target))
                    return true;
    }
    if (trait.name() == QStringLiteral("Хищник") && !feeding_action_done_ && !animal.predatorUsed && canReceiveFood(animal)) {
        for (int i = 0; i < playerCount(); ++i) {
            for (const Animal& target : players_[static_cast<std::size_t>(i)].animals)
                if (target.id != animal.id && canAttackTarget(animal, target))
                    return true;
        }
    }
    return false;
}

bool EvolutionGame::canAttackTarget(const Animal& attacker, const Animal& target) const
{
    const bool attackerSwims = hasTrait(attacker, QStringLiteral("Водоплавающее"));
    const bool targetSwims = hasTrait(target, QStringLiteral("Водоплавающее"));
    for (const PairTrait& pair : pairs_) {
        if (pair.name() == QStringLiteral("Симбиоз") && pair.secondId == target.id &&
            findAnimal(pair.firstId) >= 0)
            return false;
    }
    return attackerSwims == targetSwims &&
        (!hasTrait(target, QStringLiteral("Большой")) || hasTrait(attacker, QStringLiteral("Большой"))) &&
        (!hasTrait(target, QStringLiteral("Камуфляж")) || hasTrait(attacker, QStringLiteral("Острое зрение"))) &&
        (!hasTrait(target, QStringLiteral("Норное")) || !isFed(target));
}

int EvolutionGame::findAnimal(int animalId, int* owner) const
{
    for (int playerIndex = 0; playerIndex < playerCount(); ++playerIndex) {
        const std::vector<Animal>& animals = players_[static_cast<std::size_t>(playerIndex)].animals;
        for (int animalIndex = 0; animalIndex < static_cast<int>(animals.size()); ++animalIndex) {
            if (animals[static_cast<std::size_t>(animalIndex)].id == animalId) {
                if (owner)
                    *owner = playerIndex;
                return animalIndex;
            }
        }
    }
    return -1;
}

bool EvolutionGame::hasTrait(const Animal& animal, const QString& trait) const
{
    return std::any_of(animal.traits.begin(), animal.traits.end(),
                       [&trait](const AppliedTrait& applied) { return applied.name() == trait; });
}

bool EvolutionGame::isHumanTurn() const
{
    return active_player_ >= 0 && active_player_ < playerCount() &&
        !players_[static_cast<std::size_t>(active_player_)].bot;
}

void EvolutionGame::prepareHumanTurn(const QString& phase)
{
    const auto humans = std::count_if(players_.begin(), players_.end(),
                                      [](const Player& player) { return !player.bot; });
    if (humans == 1) {
        transfer_pending_ = false;
        resumePhase_ = phase;
        phase_ = phase;
        status_ = phase == QStringLiteral("development")
            ? QStringLiteral("%1: разыграйте карту или спасуйте.")
                  .arg(players_[static_cast<std::size_t>(active_player_)].name)
            : QStringLiteral("%1: выберите животное для кормления или пропустите ход.")
                  .arg(players_[static_cast<std::size_t>(active_player_)].name);
        if (!autoPassFeeding())
            emit stateChanged();
        return;
    }
    transfer_pending_ = true;
    resumePhase_ = phase;
    phase_ = QStringLiteral("transfer");
    status_ = QStringLiteral("Передайте устройство игроку %1.")
                  .arg(players_[static_cast<std::size_t>(active_player_)].name);
    appendLog(QStringLiteral("Ожидается передача устройства игроку %1.")
              .arg(players_[static_cast<std::size_t>(active_player_)].name));
    emit stateChanged();
}
