#pragma once

#include <QObject>
#include <QStringList>
#include <QVariantList>

#include <vector>

class QDataStream;
class QTimer;

class EvolutionGame final : public QObject
{
    Q_OBJECT
    Q_PROPERTY(bool started READ started NOTIFY stateChanged)
    Q_PROPERTY(int playerCount READ playerCount NOTIFY stateChanged)
    Q_PROPERTY(int activePlayer READ activePlayer NOTIFY stateChanged)
    Q_PROPERTY(int foodSupply READ foodSupply NOTIFY stateChanged)
    Q_PROPERTY(bool activePlayerHungry READ activePlayerHungry NOTIFY stateChanged)
    Q_PROPERTY(bool feedingActionDone READ feedingActionDone NOTIFY stateChanged)
    Q_PROPERTY(bool gameFinished READ gameFinished NOTIFY stateChanged)
    Q_PROPERTY(int round READ round NOTIFY stateChanged)
    Q_PROPERTY(int cardsRemaining READ cardsRemaining NOTIFY stateChanged)
    Q_PROPERTY(QString phase READ phase NOTIFY stateChanged)
    Q_PROPERTY(QString phaseTitle READ phaseTitle NOTIFY stateChanged)
    Q_PROPERTY(QString status READ status NOTIFY stateChanged)
    Q_PROPERTY(QString foodRoll READ foodRoll NOTIFY stateChanged)
    Q_PROPERTY(QVariantList players READ players NOTIFY stateChanged)
    Q_PROPERTY(QVariantList hand READ hand NOTIFY stateChanged)
    Q_PROPERTY(QVariantList testLog READ testLog NOTIFY stateChanged)
    Q_PROPERTY(QVariantMap defense READ defense NOTIFY stateChanged)
    Q_PROPERTY(QString persistenceError READ persistenceError NOTIFY persistenceErrorChanged)

public:
    explicit EvolutionGame(QObject* parent = nullptr, bool persistenceEnabled = true);
    ~EvolutionGame() override;

    bool started() const;
    int playerCount() const;
    int activePlayer() const;
    int foodSupply() const;
    bool activePlayerHungry() const;
    bool feedingActionDone() const;
    bool gameFinished() const;
    int round() const;
    int cardsRemaining() const;
    QString phase() const;
    QString phaseTitle() const;
    QString status() const;
    QString foodRoll() const;
    QVariantList players() const;
    QVariantList hand() const;
    QVariantList testLog() const;
    QVariantMap defense() const;
    QString persistenceError() const;

    Q_INVOKABLE bool startGame(int playerCount, int botCount);
    Q_INVOKABLE void acknowledgeTransfer();
    Q_INVOKABLE void playAnimal(int cardIndex);
    Q_INVOKABLE void playTrait(int cardIndex, int animalId, int propertyIndex);
    Q_INVOKABLE bool playPairTrait(int cardIndex, int firstId, int secondId, int propertyIndex);
    Q_INVOKABLE bool attackAnimal(int attackerId, int targetId);
    Q_INVOKABLE bool activateTrait(int animalId, int cardId);
    Q_INVOKABLE bool useFat(int animalId, int count);
    Q_INVOKABLE bool stealFood(int animalId, int targetId, bool lightFood);
    Q_INVOKABLE bool resolveDefense(const QString& action, int choice = -1);
    Q_INVOKABLE int rollFastDefense();
    Q_INVOKABLE void passDevelopment();
    Q_INVOKABLE bool rollFood();
    Q_INVOKABLE bool finishFoodRoll();
    Q_INVOKABLE void feedAnimal(int animalId);
    Q_INVOKABLE void passFeeding();
    Q_INVOKABLE void nextRound();
    Q_INVOKABLE void resetGame();

signals:
    void stateChanged();
    void persistenceErrorChanged();
    void botAction(const QVariantMap& action);

private:
    friend class EvolutionBot;
    friend class EvolutionBotEncoder;
    friend class EvolutionSimulator;

    struct Card
    {
        int id = 0;
        QString trait;
        QString secondaryTrait;
    };

    struct AppliedTrait
    {
        Card card;
        int propertyIndex = 0;
        bool fatStored = false;
        int lastUsedTurn = -1;
        int lastUsedRound = -2;

        QString name() const { return propertyIndex == 1 ? card.secondaryTrait : card.trait; }
    };

    struct Animal
    {
        int id = 0;
        Card card;
        std::vector<AppliedTrait> traits;
        int food = 0;
        int lightFood = 0;
        bool predatorUsed = false;
        bool poisoned = false;
        bool sleeping = false;
    };

    struct Player
    {
        QString name;
        QString color;
        bool bot = false;
        bool passedDevelopment = false;
        int score = 0;
        std::vector<Card> hand;
        std::vector<Animal> animals;
        std::vector<Card> discard;
    };

    struct PairTrait
    {
        Card card;
        int propertyIndex = 0;
        int firstId = 0;
        int secondId = 0;
        int lastUsedTurn = -1;
        QString name() const { return propertyIndex == 1 ? card.secondaryTrait : card.trait; }
    };
    struct FoodEvent { int animalId; bool fromSupply; };

    void createDeck(int playerCount);
    void drawCards(Player& player, int count);
    void appendLog(const QString& message);
    void setStatus(const QString& message);
    void advanceDevelopment();
    void playBotDevelopment();
    void playHeuristicDevelopment();
    void beginFeeding();
    void advanceFeeding();
    void playBotFeeding();
    void playHeuristicFeeding();
    void defendBot(int owner);
    void finishRound();
    int animalNeed(const Animal& animal) const;
    bool isFed(const Animal& animal) const;
    bool canReceiveFood(const Animal& animal) const;
    bool addFood(Animal& animal, bool light);
    bool giveFood(int animalId, bool light, bool fromSupply, int sourceAnimal = -1,
                  const QVariantList& before = QVariantList());
    bool hasBotActionListener() const;
    void emitBotFoodAction(const QVariantList& before, int animalId, bool light,
                           bool fromSupply, int sourceAnimal = -1);
    void removePairsForAnimal(int animalId);
    void continueAttack();
    bool resolveDefenseAction(const QString& action, int choice, int* rolled);
    void finishAttack(bool eaten, int discardedCard = -1);
    void finishFeedingAction(bool endTurn = false);
    void endFeedingTurn();
    bool hasFeedingAction() const;
    bool autoPassFeeding();
    void scheduleAutoPassFeeding();
    void processPairEffects();
    QVariantList pairOptions() const;
    bool resolvePair(int cardId, int sourceId);
    bool symbiosisAllowsFood(int animalId) const;
    bool canAttackTarget(const Animal& attacker, const Animal& target) const;
    bool canActivateTrait(const Animal& animal, const AppliedTrait& trait, int owner) const;
    int findAnimal(int animalId, int* owner = nullptr) const;
    bool hasPairBetween(int firstId, int secondId) const;
    bool hasTrait(const Animal& animal, const QString& trait) const;
    bool isHumanTurn() const;
    void prepareHumanTurn(const QString& phase);
    void saveGame();
    void loadGame();
    void writeState(QDataStream& stream) const;
    bool readState(QDataStream& stream);
    void setPersistenceError(const QString& error);

    std::vector<Card> deck_;
    std::vector<Player> players_;
    std::vector<PairTrait> pairs_;
    std::vector<FoodEvent> food_events_;
    QStringList testLog_;
    QString phase_ = QStringLiteral("menu");
    QString resumePhase_;
    QString status_;
    QString food_roll_;
    int active_player_ = 0;
    int first_player_ = 0;
    int food_supply_ = 0;
    int round_ = 0;
    int next_card_id_ = 1;
    int next_animal_id_ = 1;
    int feeding_turn_ = 0;
    bool transfer_pending_ = false;
    bool final_round_ = false;
    bool game_finished_ = false;
    int defense_attacker_ = -1;
    int defense_target_ = -1;
    int defense_original_target_ = -1;
    bool defense_fast_used_ = false;
    bool defense_original_fast_used_ = false;
    bool defense_redirected_ = false;
    bool feeding_action_done_ = false;
    bool human_took_supply_food_ = false;
    bool feeding_turn_changed_ = false;
    int consecutive_passes_ = 0;
    bool bot_acting_ = false;
    // The training simulator keeps the old heuristic as its opponent.
    bool heuristic_bots_ = false;
    bool bot_development_ = false;
    QVariantMap pending_bot_action_;
    QTimer* save_timer_ = nullptr;
    QString persistence_error_;
};
