#include "EvolutionBot.h"

#include "BotWeights.h"
#include "EvolutionGame.h"
#include "GraphPolicy.h"

#include <QVariantMap>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <unordered_map>

using namespace evolution_bot;

namespace {

const std::array<QString, 19> traits = {{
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

const std::array<const char*, KindCount> kindNames = {{
    "animal", "trait", "pair", "development_pass", "feed", "attack",
    "activate", "fat", "steal", "feeding_pass", "fast", "mimic", "tail", "accept"
}};

static_assert(FeatureCount == evolution_bot_weights::Features, "policy weights do not match the encoder");

bool pairTrait(const QString& name)
{
    return name == QStringLiteral("Сотрудничество") ||
           name == QStringLiteral("Взаимодействие") ||
           name == QStringLiteral("Симбиоз");
}

int graphTraitId(const QString& name)
{
    if (name.isEmpty())
        return 0;
    for (std::size_t index = 0; index < traits.size(); ++index)
        if (traits[index] == name)
            return static_cast<int>(index) + 1;
    return 20;
}

void addTraitFeatures(std::vector<float>& result, const QString& name)
{
    for (const QString& trait : traits)
        result.push_back(name == trait ? 1.0f : 0.0f);
}

const evolution_bot_weights::Network& network(int playerCount)
{
    if (playerCount >= 4)
        return evolution_bot_weights::players4;
    if (playerCount == 3)
        return evolution_bot_weights::players3;
    return evolution_bot_weights::players2;
}

} // namespace

class EvolutionBotEncoder
{
public:
    static void addAnimal(std::vector<float>& result, const EvolutionGame& game, int player, int id);
    static void addBoard(std::vector<float>& result, const EvolutionGame& game, int player);
};

void EvolutionBotEncoder::addAnimal(std::vector<float>& result, const EvolutionGame& game, int player, int id)
{
    int owner = -1;
    const int index = game.findAnimal(id, &owner);
    if (index < 0) {
        for (int i = 0; i < 17 + static_cast<int>(traits.size()); ++i)
            result.push_back(0.0f);
        return;
    }
    const auto& animal = game.players_[static_cast<std::size_t>(owner)].animals[static_cast<std::size_t>(index)];
    result.push_back(1.0f);
    result.push_back(owner == player ? 1.0f : -1.0f);
    result.push_back(animal.food / 5.0f);
    result.push_back(game.animalNeed(animal) / 5.0f);
    result.push_back(animal.sleeping ? 1.0f : 0.0f);
    result.push_back(animal.poisoned ? 1.0f : 0.0f);
    result.push_back(animal.predatorUsed ? 1.0f : 0.0f);
    result.push_back(static_cast<float>(animal.traits.size()) / 10.0f);
    result.push_back(animal.lightFood / 5.0f);
    int stored = 0;
    bool pirateUsed = false, stompUsed = false, sleptLastRound = false;
    for (const auto& trait : animal.traits) {
        stored += trait.name() == QStringLiteral("Жировой запас") && trait.fatStored;
        pirateUsed = pirateUsed || (trait.name() == QStringLiteral("Пиратство") && trait.lastUsedRound == game.round_);
        stompUsed = stompUsed || (trait.name() == QStringLiteral("Топотун") && trait.lastUsedTurn == game.feeding_turn_);
        sleptLastRound = sleptLastRound || (trait.name() == QStringLiteral("Спячка") && trait.lastUsedRound == game.round_ - 1);
    }
    result.push_back(stored / 5.0f);
    result.push_back(pirateUsed ? 1.0f : 0.0f);
    result.push_back(stompUsed ? 1.0f : 0.0f);
    result.push_back(sleptLastRound ? 1.0f : 0.0f);
    bool cooperation = false, interaction = false, symbiont = false, protectedBySymbiosis = false;
    for (const auto& pair : game.pairs_) {
        if (pair.firstId != id && pair.secondId != id)
            continue;
        cooperation = cooperation || pair.name() == QStringLiteral("Сотрудничество");
        interaction = interaction || pair.name() == QStringLiteral("Взаимодействие");
        symbiont = symbiont || (pair.name() == QStringLiteral("Симбиоз") && pair.firstId == id);
        protectedBySymbiosis = protectedBySymbiosis || (pair.name() == QStringLiteral("Симбиоз") && pair.secondId == id);
    }
    result.push_back(cooperation ? 1.0f : 0.0f);
    result.push_back(interaction ? 1.0f : 0.0f);
    result.push_back(symbiont ? 1.0f : 0.0f);
    result.push_back(protectedBySymbiosis ? 1.0f : 0.0f);
    for (const QString& trait : traits)
        result.push_back(game.hasTrait(animal, trait) ? 1.0f : 0.0f);
}

void EvolutionBotEncoder::addBoard(std::vector<float>& result, const EvolutionGame& game, int player)
{
    const auto& board = game.players_[static_cast<std::size_t>(player)].animals;
    int totalNeed = 0, totalFood = 0, hungry = 0, sleeping = 0;
    int poisoned = 0, readyPredators = 0, storedFat = 0, traitCount = 0, fed = 0;
    std::array<int, 19> counts{};
    for (const auto& animal : board) {
        totalNeed += game.animalNeed(animal);
        totalFood += animal.food;
        hungry += !game.isFed(animal);
        fed += game.isFed(animal);
        sleeping += animal.sleeping;
        poisoned += animal.poisoned;
        readyPredators += game.hasTrait(animal, QStringLiteral("Хищник")) && !animal.predatorUsed;
        for (const auto& applied : animal.traits) {
            ++traitCount;
            storedFat += applied.name() == QStringLiteral("Жировой запас") && applied.fatStored;
            for (std::size_t i = 0; i < traits.size(); ++i)
                counts[i] += applied.name() == traits[i];
        }
    }
    for (const auto& pair : game.pairs_) {
        int owner = -1;
        if (game.findAnimal(pair.firstId, &owner) < 0 || owner != player)
            continue;
        ++traitCount;
        for (std::size_t i = 0; i < traits.size(); ++i)
            counts[i] += pair.name() == traits[i];
    }
    result.push_back(totalNeed / 20.0f);
    result.push_back(totalFood / 20.0f);
    result.push_back(hungry / 10.0f);
    result.push_back(fed / 10.0f);
    result.push_back(sleeping / 10.0f);
    result.push_back(poisoned / 10.0f);
    result.push_back(readyPredators / 10.0f);
    result.push_back(storedFat / 10.0f);
    result.push_back(traitCount / 20.0f);
    for (int count : counts)
        result.push_back(count / 10.0f);
}

const char* EvolutionBot::kindName(Kind kind)
{
    return kind >= 0 && kind < KindCount ? kindNames[static_cast<std::size_t>(kind)] : "";
}

std::vector<float> EvolutionBot::features(const EvolutionGame& game, int player, const Action& action)
{
    const auto& own = game.players_[static_cast<std::size_t>(player)];
    int otherPlayer = (player + 1) % game.playerCount();
    for (int offset = 1; offset < game.playerCount(); ++offset) {
        const int candidate = (player + offset) % game.playerCount();
        const auto& candidateState = game.players_[static_cast<std::size_t>(candidate)];
        const auto& selectedState = game.players_[static_cast<std::size_t>(otherPlayer)];
        if (candidateState.score > selectedState.score ||
            (candidateState.score == selectedState.score &&
             candidateState.animals.size() > selectedState.animals.size()))
            otherPlayer = candidate;
    }
    const auto& other = game.players_[static_cast<std::size_t>(otherPlayer)];
    std::vector<float> result;
    result.reserve(FeatureCount);
    result.push_back(game.round_ / 10.0f);
    result.push_back(game.food_supply_ / 10.0f);
    result.push_back(static_cast<float>(own.hand.size()) / 10.0f);
    result.push_back(static_cast<float>(other.hand.size()) / 10.0f);
    result.push_back(static_cast<float>(own.animals.size()) / 10.0f);
    result.push_back(static_cast<float>(other.animals.size()) / 10.0f);
    result.push_back(own.score / 30.0f);
    result.push_back(other.score / 30.0f);
    result.push_back(static_cast<float>(own.discard.size()) / 42.0f);
    result.push_back(static_cast<float>(other.discard.size()) / 42.0f);
    result.push_back(game.final_round_ ? 1.0f : 0.0f);
    result.push_back(game.feeding_action_done_ ? 1.0f : 0.0f);
    result.push_back(game.active_player_ == player ? 1.0f : 0.0f);
    for (const QString& trait : traits) {
        int count = 0;
        for (const auto& card : own.hand)
            count += (card.trait == trait) + (card.secondaryTrait == trait);
        result.push_back(count / 10.0f);
    }
    for (int kind = 0; kind < KindCount; ++kind)
        result.push_back(action.kind == kind ? 1.0f : 0.0f);
    addTraitFeatures(result, action.trait);
    const bool cardAction = action.kind == Animal || action.kind == Trait || action.kind == Pair;
    if (cardAction) {
        const auto& card = own.hand[static_cast<std::size_t>(action.card)];
        addTraitFeatures(result, card.trait);
        addTraitFeatures(result, card.secondaryTrait);
    } else {
        addTraitFeatures(result, QString());
        addTraitFeatures(result, QString());
    }
    EvolutionBotEncoder::addAnimal(result, game, player, action.first);
    EvolutionBotEncoder::addAnimal(result, game, player, action.second);
    result.push_back(action.amount / 5.0f);
    result.push_back(static_cast<float>(action.property));
    result.push_back(cardAction ? (action.card + 1) / 10.0f : 0.0f);
    const int firstIndex = game.findAnimal(action.first);
    const int secondIndex = game.findAnimal(action.second);
    result.push_back(firstIndex >= 0 ? (firstIndex + 1) / 10.0f : 0.0f);
    result.push_back(secondIndex >= 0 ? (secondIndex + 1) / 10.0f : 0.0f);
    EvolutionBotEncoder::addBoard(result, game, player);
    EvolutionBotEncoder::addBoard(result, game, otherPlayer);
    result.push_back(game.first_player_ == player ? 1.0f : 0.0f);
    return result;
}

std::vector<Action> EvolutionBot::developmentActions(const EvolutionGame& game)
{
    std::vector<Action> actions;
    const int player = game.active_player_;
    const auto& own = game.players_[static_cast<std::size_t>(player)];
    for (int cardIndex = 0; cardIndex < static_cast<int>(own.hand.size()); ++cardIndex) {
        actions.push_back({Animal, cardIndex});
        const auto& card = own.hand[static_cast<std::size_t>(cardIndex)];
        for (int property = 0; property < 2; ++property) {
            const QString name = property ? card.secondaryTrait : card.trait;
            if (name.isEmpty())
                continue;
            if (pairTrait(name)) {
                for (std::size_t i = 0; i + 1 < own.animals.size(); ++i) {
                    const int first = own.animals[i].id;
                    const int second = own.animals[i + 1].id;
                    if (!game.hasPairBetween(first, second)) {
                        actions.push_back({Pair, cardIndex, first, second, property, 0, name});
                        if (name == QStringLiteral("Симбиоз"))
                            actions.push_back({Pair, cardIndex, second, first, property, 0, name});
                    }
                }
                continue;
            }
            const bool parasite = name == QStringLiteral("Паразит");
            for (int targetPlayer = 0; targetPlayer < game.playerCount(); ++targetPlayer) {
                if (parasite != (targetPlayer != player))
                    continue;
                for (const auto& animal : game.players_[static_cast<std::size_t>(targetPlayer)].animals) {
                    if (game.hasTrait(animal, name) && name != QStringLiteral("Жировой запас"))
                        continue;
                    if ((name == QStringLiteral("Хищник") && game.hasTrait(animal, QStringLiteral("Падальщик"))) ||
                        (name == QStringLiteral("Падальщик") && game.hasTrait(animal, QStringLiteral("Хищник"))))
                        continue;
                    actions.push_back({Trait, cardIndex, animal.id, -1, property, 0, name});
                }
            }
        }
    }
    actions.push_back({DevelopmentPass});
    return actions;
}

std::vector<Action> EvolutionBot::feedingActions(const EvolutionGame& game)
{
    std::vector<Action> actions;
    const int player = game.active_player_;
    const auto& own = game.players_[static_cast<std::size_t>(player)];
    for (const auto& animal : own.animals) {
        if (!game.feeding_action_done_ && game.food_supply_ > 0 && game.canReceiveFood(animal))
            actions.push_back({Feed, -1, animal.id});
        if (!game.feeding_action_done_ && !animal.predatorUsed &&
            game.hasTrait(animal, QStringLiteral("Хищник")) && game.canReceiveFood(animal)) {
            for (const auto& p : game.players_)
                for (const auto& target : p.animals)
                    if (target.id != animal.id && game.canAttackTarget(animal, target))
                        actions.push_back({Attack, -1, animal.id, target.id, 0, 0, QStringLiteral("Хищник")});
        }
        const int stored = static_cast<int>(std::count_if(animal.traits.begin(), animal.traits.end(),
            [](const EvolutionGame::AppliedTrait& t) { return t.name() == QStringLiteral("Жировой запас") && t.fatStored; }));
        if (!game.feeding_action_done_ && !animal.sleeping) {
            const int maximum = std::min(stored, game.animalNeed(animal) - animal.food);
            for (int count = 1; count <= maximum; ++count)
                actions.push_back({Fat, -1, animal.id, -1, 0, count, QStringLiteral("Жировой запас")});
        }
        for (const auto& trait : animal.traits) {
            const QString name = trait.name();
            if ((name == QStringLiteral("Топотун") || name == QStringLiteral("Спячка")) &&
                game.canActivateTrait(animal, trait, player))
                actions.push_back({Activate, trait.card.id, animal.id, -1, 0, 0, name});
            if (name != QStringLiteral("Пиратство") || trait.lastUsedRound == game.round_ ||
                !game.canReceiveFood(animal))
                continue;
            for (const auto& p : game.players_) {
                for (const auto& target : p.animals) {
                    if (target.id == animal.id || game.isFed(target))
                        continue;
                    if (target.lightFood > 0)
                        actions.push_back({Steal, -1, animal.id, target.id, 0, 1, name});
                    if (target.food - target.lightFood > 0)
                        actions.push_back({Steal, -1, animal.id, target.id, 0, 0, name});
                }
            }
        }
    }
    if (game.feeding_action_done_ || game.food_supply_ <= 0 || !game.activePlayerHungry())
        actions.push_back({FeedingPass});
    return actions;
}

std::vector<Action> EvolutionBot::defenseActions(const EvolutionGame& game)
{
    std::vector<Action> actions;
    const QVariantMap defense = game.defense();
    if (defense.isEmpty())
        return actions;
    const int target = defense.value(QStringLiteral("target")).toInt();
    if (defense.value(QStringLiteral("fast")).toBool()) {
        actions.push_back({Fast, -1, target, game.defense_attacker_, 0, 0, QStringLiteral("Быстрое")});
        return actions;
    }
    const QVariantList alternatives = defense.value(QStringLiteral("alternatives")).toList();
    for (const QVariant& item : alternatives)
        actions.push_back({Mimic, -1, target, item.toMap().value(QStringLiteral("id")).toInt(),
                           0, 0, QStringLiteral("Мимикрия")});
    for (const QVariant& item : defense.value(QStringLiteral("cards")).toList()) {
        const QVariantMap card = item.toMap();
        actions.push_back({Tail, card.value(QStringLiteral("id")).toInt(), target,
                           game.defense_attacker_, 0, 0, card.value(QStringLiteral("name")).toString()});
    }
    if (alternatives.isEmpty())
        actions.push_back({Accept, -1, target, game.defense_attacker_});
    return actions;
}

float EvolutionBot::score(int playerCount, const std::vector<float>& input)
{
    const auto& net = network(playerCount);
    float result = net.outputBias;
    for (int unit = 0; unit < evolution_bot_weights::Hidden; ++unit) {
        const float* row = net.hiddenWeight + unit * FeatureCount;
        float sum = net.hiddenBias[unit];
        for (int i = 0; i < FeatureCount && i < static_cast<int>(input.size()); ++i)
            sum += row[i] * input[static_cast<std::size_t>(i)];
        result += net.outputWeight[unit] * std::tanh(sum);
    }
    return result;
}

float EvolutionBot::probeScore(int playerCount)
{
    std::vector<float> probe;
    probe.reserve(FeatureCount);
    for (int i = 0; i < FeatureCount; ++i)
        probe.push_back(static_cast<float>(std::sin(i * 0.37) * 0.8));
    return score(playerCount, probe);
}

float EvolutionBot::networkProbeScore(int playerCount)
{
    return network(playerCount).probeScore;
}

std::vector<float> EvolutionBot::graphScores(const EvolutionGame& game, int player,
                                             const std::vector<Action>& actions)
{
    if (actions.empty())
        return {};
    evolution_graph::Observation observation;
    observation.global = {{
        game.round_ / 10.0f, game.food_supply_ / 10.0f,
        static_cast<float>(game.final_round_), static_cast<float>(game.feeding_action_done_),
        static_cast<float>(game.active_player_ == player),
        static_cast<float>(game.first_player_ == player), game.feeding_turn_ / 20.0f
    }};
    observation.phase = actions.front().kind >= Fast ? 2 :
        (game.phase_ == QStringLiteral("development") ? 0 : 1);
    std::unordered_map<int, int> animalIndices;
    for (int offset = 0; offset < game.playerCount(); ++offset) {
        const auto& state = game.players_[static_cast<std::size_t>((player + offset) % game.playerCount())];
        observation.players.push_back({{
            state.score / 30.0f, static_cast<float>(state.hand.size()) / 10.0f,
            static_cast<float>(state.animals.size()) / 10.0f,
            static_cast<float>(state.discard.size()) / 42.0f,
            static_cast<float>(state.passedDevelopment)
        }});
        for (const auto& animal : state.animals) {
            animalIndices.emplace(animal.id, static_cast<int>(observation.animals.size()));
            evolution_graph::Animal encoded{};
            encoded.owner = offset;
            int stored = 0;
            bool pirateUsed = false, stompUsed = false, sleptLastRound = false;
            for (const auto& applied : animal.traits) {
                const QString name = applied.name();
                const int id = graphTraitId(name);
                if (id > 0)
                    encoded.features[12 + id - 1] = 1.0f;
                stored += name == QStringLiteral("Жировой запас") && applied.fatStored;
                pirateUsed = pirateUsed ||
                    (name == QStringLiteral("Пиратство") && applied.lastUsedRound == game.round_);
                stompUsed = stompUsed ||
                    (name == QStringLiteral("Топотун") && applied.lastUsedTurn == game.feeding_turn_);
                sleptLastRound = sleptLastRound ||
                    (name == QStringLiteral("Спячка") && applied.lastUsedRound == game.round_ - 1);
            }
            encoded.features[0] = animal.food / 5.0f;
            encoded.features[1] = game.animalNeed(animal) / 5.0f;
            encoded.features[2] = animal.lightFood / 5.0f;
            encoded.features[3] = static_cast<float>(animal.sleeping);
            encoded.features[4] = static_cast<float>(animal.poisoned);
            encoded.features[5] = static_cast<float>(animal.predatorUsed);
            encoded.features[6] = static_cast<float>(animal.traits.size()) / 10.0f;
            encoded.features[7] = stored / 5.0f;
            encoded.features[8] = static_cast<float>(pirateUsed);
            encoded.features[9] = static_cast<float>(stompUsed);
            encoded.features[10] = static_cast<float>(sleptLastRound);
            encoded.features[11] = static_cast<float>(game.isFed(animal));
            observation.animals.push_back(encoded);
        }
    }
    for (const auto& card : game.players_[static_cast<std::size_t>(player)].hand)
        observation.hand.push_back({{graphTraitId(card.trait), graphTraitId(card.secondaryTrait)}});
    for (const auto& pair : game.pairs_) {
        const auto first = animalIndices.find(pair.firstId);
        const auto second = animalIndices.find(pair.secondId);
        if (first != animalIndices.end() && second != animalIndices.end())
            observation.edges.push_back({first->second, second->second, graphTraitId(pair.name())});
    }
    std::vector<evolution_graph::Action> candidates;
    candidates.reserve(actions.size());
    for (const Action& action : actions) {
        const bool cardAction = action.kind == Animal || action.kind == Trait || action.kind == Pair;
        const int card = cardAction && action.card >= 0 &&
            action.card < static_cast<int>(observation.hand.size()) ? action.card : -1;
        const auto first = animalIndices.find(action.first);
        const auto second = animalIndices.find(action.second);
        candidates.push_back({
            static_cast<int>(action.kind), graphTraitId(action.trait), card,
            first == animalIndices.end() ? -1 : first->second,
            second == animalIndices.end() ? -1 : second->second,
            action.amount / 5.0f, static_cast<float>(action.property)
        });
    }
    return evolution_graph::score(observation, candidates);
}

int EvolutionBot::choose(const EvolutionGame& game, int player, const std::vector<Action>& actions)
{
    const auto scores = graphScores(game, player, actions);
    if (scores.empty())
        return -1;
    return static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

bool EvolutionBot::apply(EvolutionGame& game, const Action& a)
{
    switch (a.kind) {
    case Animal: {
        const int player = game.active_player_;
        const std::size_t count = game.players_[static_cast<std::size_t>(player)].hand.size();
        game.playAnimal(a.card);
        return game.players_[static_cast<std::size_t>(player)].hand.size() + 1 == count;
    }
    case Trait: {
        const int player = game.active_player_;
        const std::size_t count = game.players_[static_cast<std::size_t>(player)].hand.size();
        game.playTrait(a.card, a.first, a.property);
        return game.players_[static_cast<std::size_t>(player)].hand.size() + 1 == count;
    }
    case Pair: return game.playPairTrait(a.card, a.first, a.second, a.property);
    case DevelopmentPass: {
        const int player = game.active_player_;
        game.passDevelopment();
        return game.players_[static_cast<std::size_t>(player)].passedDevelopment;
    }
    case Feed: {
        const int supply = game.food_supply_;
        game.feedAnimal(a.first);
        return game.feeding_action_done_ && game.food_supply_ < supply;
    }
    case Attack: return game.attackAnimal(a.first, a.second);
    case Activate: return game.activateTrait(a.first, a.card);
    case Fat: return game.useFat(a.first, a.amount);
    case Steal: return game.stealFood(a.first, a.second, a.amount == 1);
    case FeedingPass: {
        const int turn = game.feeding_turn_;
        game.passFeeding();
        return game.feeding_turn_ != turn || game.phase_ != QStringLiteral("feeding");
    }
    case Fast: return game.resolveDefense(QStringLiteral("fast"));
    case Mimic: return game.resolveDefense(QStringLiteral("mimic"), a.second);
    case Tail: return game.resolveDefense(QStringLiteral("tail"), a.card);
    case Accept: return game.resolveDefense(QStringLiteral("accept"));
    case KindCount: break;
    }
    return false;
}
