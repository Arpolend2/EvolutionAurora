#pragma once

#include "GraphBotWeights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace evolution_graph {

using Vector = std::array<float, 64>;

struct Animal {
    int owner;
    std::array<float, 32> features{};
};
struct Edge { int first, second, trait; };
struct Action {
    int kind, trait, card, first, second;
    float amount, property;
};
struct Observation {
    std::array<float, 7> global{};
    int phase = 0;
    std::vector<std::array<float, 5>> players;
    std::vector<std::array<int, 2>> hand;
    std::vector<Animal> animals;
    std::vector<Edge> edges;
};

inline Vector linear(const float* weight, const float* bias, const float* input, int size)
{
    Vector output{};
    for (int i = 0; i < 64; ++i) {
        float sum = bias[i];
        for (int j = 0; j < size; ++j)
            sum += weight[i * size + j] * input[j];
        output[i] = sum;
    }
    return output;
}

inline void add(Vector& dest, const Vector& src)
{
    for (int i = 0; i < 64; ++i)
        dest[i] += src[i];
}

inline void divide(Vector& vector, int count)
{
    if (count > 0)
        for (float& value : vector)
            value /= count;
}

inline std::vector<float> score(const Observation& obs, const std::vector<Action>& actions)
{
    using namespace evolution_graph_weights;
    std::vector<Vector> cards;
    Vector handPool{};
    for (const auto& card : obs.hand) {
        std::array<float, 32> input{};
        for (int j = 0; j < 32; ++j)
            input[j] = trait_embedding_weight[card[0] * 32 + j] +
                       trait_embedding_weight[card[1] * 32 + j];
        Vector encoded = linear(card_encoder_0_weight, card_encoder_0_bias, input.data(), 32);
        for (float& value : encoded)
            value = std::tanh(value);
        cards.push_back(encoded);
        add(handPool, encoded);
    }
    divide(handPool, static_cast<int>(cards.size()));

    std::vector<Vector> nodes;
    for (const auto& animal : obs.animals)
        nodes.push_back(linear(animal_encoder_weight, animal_encoder_bias, animal.features.data(), 32));
    for (int iteration = 0; iteration < 2; ++iteration) {
        std::vector<Vector> aggregates(nodes.size());
        for (const Edge& edge : obs.edges) {
            for (int direction = 0; direction < 2; ++direction) {
                const int source = direction == 0 ? edge.first : edge.second;
                const int target = direction == 0 ? edge.second : edge.first;
                std::array<float, 104> input{};
                std::copy(nodes[source].begin(), nodes[source].end(), input.begin());
                std::copy_n(trait_embedding_weight + edge.trait * 32, 32, input.begin() + 64);
                std::copy_n(edge_direction_weight + direction * 8, 8, input.begin() + 96);
                Vector hidden = linear(message_0_weight, message_0_bias, input.data(), 104);
                for (float& value : hidden)
                    value = std::max(0.0f, value);
                add(aggregates[target], linear(message_2_weight, message_2_bias, hidden.data(), 64));
            }
        }
        for (std::size_t n = 0; n < nodes.size(); ++n) {
            std::array<float, 128> input{};
            std::copy(nodes[n].begin(), nodes[n].end(), input.begin());
            std::copy(aggregates[n].begin(), aggregates[n].end(), input.begin() + 64);
            Vector hidden = linear(node_update_0_weight, node_update_0_bias, input.data(), 128);
            for (float& value : hidden)
                value = std::max(0.0f, value);
            Vector update = linear(node_update_2_weight, node_update_2_bias, hidden.data(), 64);
            add(update, nodes[n]);
            float mean = 0.0f;
            for (float value : update)
                mean += value;
            mean /= 64.0f;
            float variance = 0.0f;
            for (float value : update)
                variance += (value - mean) * (value - mean);
            const float scale = 1.0f / std::sqrt(variance / 64.0f + 1e-5f);
            for (int i = 0; i < 64; ++i)
                nodes[n][i] = (update[i] - mean) * scale * node_norm_weight[i] + node_norm_bias[i];
        }
    }

    std::vector<Vector> players(obs.players.size());
    std::vector<int> counts(players.size());
    Vector board{};
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        add(players[obs.animals[i].owner], nodes[i]);
        ++counts[obs.animals[i].owner];
        add(board, nodes[i]);
    }
    divide(board, static_cast<int>(nodes.size()));
    for (std::size_t i = 0; i < players.size(); ++i) {
        divide(players[i], counts[i]);
        add(players[i], linear(player_encoder_weight, player_encoder_bias, obs.players[i].data(), 5));
        for (int j = 0; j < 64; ++j)
            players[i][j] += role_embedding_weight[(i == 0 ? 1 : 0) * 64 + j];
    }
    add(players[0], handPool);
    Vector opponents{};
    for (std::size_t i = 1; i < players.size(); ++i)
        add(opponents, players[i]);
    divide(opponents, static_cast<int>(players.size()) - 1);
    std::array<float, 271> stateInput{};
    std::copy(obs.global.begin(), obs.global.end(), stateInput.begin());
    std::copy_n(phase_embedding_weight + obs.phase * 8, 8, stateInput.begin() + 7);
    std::copy(players[0].begin(), players[0].end(), stateInput.begin() + 15);
    std::copy(opponents.begin(), opponents.end(), stateInput.begin() + 79);
    std::copy(board.begin(), board.end(), stateInput.begin() + 143);
    std::copy(handPool.begin(), handPool.end(), stateInput.begin() + 207);
    Vector state = linear(state_encoder_0_weight, state_encoder_0_bias, stateInput.data(), 271);
    for (float& value : state)
        value = std::tanh(value);

    std::vector<float> scores;
    scores.reserve(actions.size());
    for (const Action& action : actions) {
        std::array<float, 307> input{};
        std::copy(state.begin(), state.end(), input.begin());
        std::copy_n(kind_embedding_weight + action.kind * 16, 16, input.begin() + 64);
        std::copy_n(trait_embedding_weight + action.trait * 32, 32, input.begin() + 80);
        if (action.card >= 0)
            std::copy(cards[action.card].begin(), cards[action.card].end(), input.begin() + 112);
        if (action.first >= 0)
            std::copy(nodes[action.first].begin(), nodes[action.first].end(), input.begin() + 176);
        if (action.second >= 0)
            std::copy(nodes[action.second].begin(), nodes[action.second].end(), input.begin() + 240);
        input[304] = action.amount;
        input[305] = action.property;
        input[306] = action.card >= 0 ? 1.0f : 0.0f;
        Vector hidden = linear(action_head_0_weight, action_head_0_bias, input.data(), 307);
        float value = action_head_2_bias[0];
        for (int i = 0; i < 64; ++i)
            value += action_head_2_weight[i] * std::max(0.0f, hidden[i]);
        scores.push_back(value);
    }
    return scores;
}

} // namespace evolution_graph
