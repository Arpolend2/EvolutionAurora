import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "evolution-graph-v1"
FEATURES = 237
GLOBAL_FEATURES = 7
PLAYER_FEATURES = 5
ANIMAL_FEATURES = 12
ANIMAL_TRAITS = 20
TRAIT_VOCAB = 21
ACTION_KINDS = 14
WIDTH = 64

PHASES = {"development": 0, "feeding": 1, "defense": 2}


def _dense_lookup(table, indices):
    selection = (indices.unsqueeze(-1) == torch.arange(
        table.shape[1], device=table.device
    )).to(table.dtype)
    return torch.bmm(selection, table)


def _dense_aggregate(messages, indices, node_count):
    targets = (indices.unsqueeze(-1) == torch.arange(
        node_count, device=messages.device
    )).to(messages.dtype)
    return torch.bmm(targets.transpose(1, 2), messages)


def _validate_observation(observation, actions):
    if observation.get("phase") not in PHASES:
        raise ValueError("structured observation has an unknown phase")
    if len(observation.get("global", ())) != GLOBAL_FEATURES:
        raise ValueError("structured observation has invalid global features")
    players = observation.get("players", ())
    if not 2 <= len(players) <= 4 or any(
            len(player.get("features", ())) != PLAYER_FEATURES for player in players):
        raise ValueError("structured observation has invalid players")
    for card in observation.get("hand", ()):
        if len(card) != 2 or any(not 0 <= trait < TRAIT_VOCAB for trait in card):
            raise ValueError("structured hand has invalid card traits")
    animals = observation.get("animals", ())
    for animal in animals:
        if (not 0 <= animal.get("owner", -1) < len(players) or
                len(animal.get("features", ())) != ANIMAL_FEATURES):
            raise ValueError("structured observation has an invalid animal")
        if any(not 1 <= trait < TRAIT_VOCAB for trait in animal.get("traits", ())):
            raise ValueError("structured animal has an invalid trait")
    for edge in observation.get("pairs", ()):
        if (len(edge) != 3 or not 0 <= edge[0] < len(animals) or
                not 0 <= edge[1] < len(animals) or not 1 <= edge[2] < TRAIT_VOCAB):
            raise ValueError("structured observation has an invalid pair edge")
    if not actions:
        raise ValueError("structured state has no legal actions")
    for action in actions:
        if (not 0 <= action.get("kind_id", -1) < ACTION_KINDS or
                not 0 <= action.get("trait_id", -1) < TRAIT_VOCAB):
            raise ValueError("structured action has an invalid kind or trait")
        for field in ("card_index", "first_animal", "second_animal"):
            index = action.get(field, -1)
            maximum = len(observation["hand"]) if field == "card_index" else len(animals)
            if index < -1 or index >= maximum:
                raise ValueError(f"structured action has invalid {field}")
        if len(action.get("features", ())) != FEATURES:
            raise ValueError("structured action has invalid legacy features")


def _collate(examples, device):
    for example in examples:
        _validate_observation(example["observation"], example["actions"])

    batch = len(examples)
    max_players = max(len(item["observation"]["players"]) for item in examples)
    max_animals = max(1, max(len(item["observation"]["animals"]) for item in examples))
    max_hand = max(1, max(len(item["observation"]["hand"]) for item in examples))
    max_edges = max(1, max(len(item["observation"]["pairs"]) for item in examples))
    max_actions = max(len(item["actions"]) for item in examples)

    global_features = torch.zeros(batch, GLOBAL_FEATURES)
    phases = torch.zeros(batch, dtype=torch.long)
    player_features = torch.zeros(batch, max_players, PLAYER_FEATURES)
    player_mask = torch.zeros(batch, max_players, dtype=torch.bool)
    hand_traits = torch.zeros(batch, max_hand, 2, dtype=torch.long)
    hand_mask = torch.zeros(batch, max_hand, dtype=torch.bool)
    animal_features = torch.zeros(batch, max_animals, ANIMAL_FEATURES)
    animal_traits = torch.zeros(batch, max_animals, ANIMAL_TRAITS)
    animal_owner = torch.zeros(batch, max_animals, dtype=torch.long)
    animal_mask = torch.zeros(batch, max_animals, dtype=torch.bool)
    edges = torch.zeros(batch, max_edges, 3, dtype=torch.long)
    edge_mask = torch.zeros(batch, max_edges, dtype=torch.bool)
    action_kind = torch.zeros(batch, max_actions, dtype=torch.long)
    action_trait = torch.zeros(batch, max_actions, dtype=torch.long)
    action_card = torch.full((batch, max_actions), -1, dtype=torch.long)
    action_first = torch.full((batch, max_actions), -1, dtype=torch.long)
    action_second = torch.full((batch, max_actions), -1, dtype=torch.long)
    action_values = torch.zeros(batch, max_actions, 3)
    action_mask = torch.zeros(batch, max_actions, dtype=torch.bool)

    for row, example in enumerate(examples):
        observation = example["observation"]
        global_features[row] = torch.as_tensor(observation["global"], dtype=torch.float32)
        phases[row] = PHASES[observation["phase"]]
        for index, player in enumerate(observation["players"]):
            player_features[row, index] = torch.as_tensor(
                player["features"], dtype=torch.float32
            )
            player_mask[row, index] = True
        for index, card in enumerate(observation["hand"]):
            if len(card) != 2 or any(not 0 <= trait < TRAIT_VOCAB for trait in card):
                raise ValueError("structured hand has invalid card traits")
            hand_traits[row, index] = torch.as_tensor(card, dtype=torch.long)
            hand_mask[row, index] = True
        for index, animal in enumerate(observation["animals"]):
            animal_features[row, index] = torch.as_tensor(
                animal["features"], dtype=torch.float32
            )
            animal_owner[row, index] = animal["owner"]
            animal_mask[row, index] = True
            for trait in animal["traits"]:
                animal_traits[row, index, trait - 1] = 1.0
        for index, edge in enumerate(observation["pairs"]):
            edges[row, index] = torch.as_tensor(edge, dtype=torch.long)
            edge_mask[row, index] = True
        for index, action in enumerate(example["actions"]):
            action_kind[row, index] = action["kind_id"]
            action_trait[row, index] = action["trait_id"]
            action_card[row, index] = action.get("card_index", -1)
            action_first[row, index] = action.get("first_animal", -1)
            action_second[row, index] = action.get("second_animal", -1)
            action_values[row, index] = torch.tensor(
                [action.get("amount", 0.0), action.get("property", 0), float(
                    action.get("card_index", -1) >= 0
                )],
                dtype=torch.float32,
            )
            action_mask[row, index] = True

    tensors = (
        global_features, phases, player_features, player_mask, hand_traits, hand_mask,
        animal_features, animal_traits, animal_owner, animal_mask, edges, edge_mask,
        action_kind, action_trait, action_card, action_first, action_second, action_values,
        action_mask,
    )
    return tuple(value.to(device) for value in tensors)


class StructuredPolicy(nn.Module):
    structured = True

    def __init__(self):
        super().__init__()
        self.trait_embedding = nn.Embedding(TRAIT_VOCAB, 32, padding_idx=0)
        self.kind_embedding = nn.Embedding(ACTION_KINDS, 16)
        self.phase_embedding = nn.Embedding(len(PHASES), 8)
        self.role_embedding = nn.Embedding(2, WIDTH)
        self.player_encoder = nn.Linear(PLAYER_FEATURES, WIDTH)
        self.card_encoder = nn.Sequential(nn.Linear(32, WIDTH), nn.Tanh())
        self.animal_encoder = nn.Linear(ANIMAL_FEATURES + ANIMAL_TRAITS, WIDTH)
        self.edge_direction = nn.Embedding(2, 8)
        self.message = nn.Sequential(
            nn.Linear(WIDTH + 32 + 8, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
        )
        self.node_update = nn.Sequential(
            nn.Linear(WIDTH * 2, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
        )
        self.node_norm = nn.LayerNorm(WIDTH)
        self.state_encoder = nn.Sequential(
            nn.Linear(GLOBAL_FEATURES + 8 + WIDTH * 4, WIDTH),
            nn.Tanh(),
        )
        self.action_head = nn.Sequential(
            nn.Linear(WIDTH * 4 + 16 + 32 + 3, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(WIDTH, WIDTH),
            nn.Tanh(),
            nn.Linear(WIDTH, 1),
        )

    def forward(self, example):
        return self.score_observation(example["observation"], example["actions"])

    def _encode(self, tensors):
        (global_features, phases, player_features, player_mask, hand_traits, hand_mask,
         animal_features, animal_traits, animal_owner, animal_mask, edges, edge_mask,
         action_kind, action_trait, action_card, action_first, action_second,
         action_values, action_mask) = tensors
        batch, max_players = player_mask.shape
        max_animals = animal_mask.shape[1]
        max_hand = hand_mask.shape[1]
        directml = global_features.device.type == "privateuseone"
        card_vectors = self.trait_embedding(hand_traits).sum(dim=2)
        card_vectors = self.card_encoder(card_vectors)
        card_vectors = card_vectors * hand_mask.unsqueeze(-1).to(card_vectors.dtype)
        hand_pool = card_vectors.sum(dim=1) / hand_mask.sum(dim=1, keepdim=True).clamp_min(1)

        node_features = torch.cat((animal_features, animal_traits), dim=-1)
        nodes = self.animal_encoder(node_features)
        nodes = nodes * animal_mask.unsqueeze(-1).to(nodes.dtype)
        player_index = torch.arange(max_players, device=nodes.device).view(1, -1)
        is_self = (player_index == 0).long().expand(batch, -1)
        players = self.player_encoder(player_features) + self.role_embedding(is_self)

        safe_owner = animal_owner.clamp(max=max_players - 1)
        if directml:
            owner_mask = (safe_owner.unsqueeze(-1) == player_index.unsqueeze(1)).to(nodes.dtype)
        else:
            owner_mask = F.one_hot(safe_owner, num_classes=max_players).to(nodes.dtype)
        owner_mask = owner_mask * animal_mask.unsqueeze(-1).to(nodes.dtype)
        owner_counts = owner_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        owner_pool = torch.einsum("bnp,bnd->bpd", owner_mask, nodes) / owner_counts
        players = players + owner_pool
        players = torch.cat((players[:, :1] + hand_pool.unsqueeze(1), players[:, 1:]), dim=1)

        edge_types = edges[:, :, 2].clamp(max=TRAIT_VOCAB - 1)
        if directml:
            source_indices = torch.cat((edges[:, :, 0], edges[:, :, 1]), dim=1)
            target_indices = torch.cat((edges[:, :, 1], edges[:, :, 0]), dim=1)
            animal_ids = torch.arange(max_animals, device=nodes.device)
            source_selection = (source_indices.unsqueeze(-1) == animal_ids).to(nodes.dtype)
            target_selection = (target_indices.unsqueeze(-1) == animal_ids).to(nodes.dtype)
            directed_types = torch.cat((edge_types, edge_types), dim=1)
            directed_mask = torch.cat((edge_mask, edge_mask), dim=1)
            directions = torch.cat((torch.zeros_like(edge_types),
                                    torch.ones_like(edge_types)), dim=1)
            edge_vectors = self.trait_embedding(directed_types)
            direction_vectors = self.edge_direction(directions)

        def gather_rows(table, indices):
            if directml and torch.is_grad_enabled():
                # DirectML gather backward can silently drop repeated-index contributions.
                return _dense_lookup(table, indices)
            return table.gather(1, indices.unsqueeze(-1).expand(-1, -1, table.shape[-1]))

        for _ in range(2):
            if directml:
                source_nodes = torch.bmm(source_selection, nodes)
                messages = self.message(torch.cat(
                    (source_nodes, edge_vectors, direction_vectors), dim=-1
                ))
                messages = messages * directed_mask.unsqueeze(-1).to(messages.dtype)
                aggregate = torch.bmm(target_selection.transpose(1, 2), messages)
            else:
                aggregate = torch.zeros_like(nodes)
                for direction, source_column, target_column in (
                        (0, 0, 1), (1, 1, 0)):
                    source_index = edges[:, :, source_column].clamp(min=0, max=max_animals - 1)
                    target_index = edges[:, :, target_column].clamp(min=0, max=max_animals - 1)
                    source_nodes = gather_rows(nodes, source_index)
                    direction_ids = torch.full_like(edge_types, direction)
                    edge_embedding = self.trait_embedding(edge_types)
                    direction_embedding = self.edge_direction(direction_ids)
                    messages = self.message(torch.cat(
                        (source_nodes, edge_embedding, direction_embedding), dim=-1
                    ))
                    messages = messages * edge_mask.unsqueeze(-1).to(messages.dtype)
                    aggregate.scatter_add_(
                        1,
                        target_index.unsqueeze(-1).expand(-1, -1, WIDTH),
                        messages,
                    )
            nodes = self.node_norm(nodes + self.node_update(torch.cat((nodes, aggregate), dim=-1)))
            nodes = nodes * animal_mask.unsqueeze(-1).to(nodes.dtype)

        owner_pool = torch.einsum("bnp,bnd->bpd", owner_mask, nodes) / owner_counts
        players = self.player_encoder(player_features) + self.role_embedding(is_self) + owner_pool
        players = torch.cat((players[:, :1] + hand_pool.unsqueeze(1), players[:, 1:]), dim=1)
        self_state = players[:, 0]
        opponent_mask = player_mask.clone()
        opponent_mask[:, 0] = False
        opponents = (players * opponent_mask.unsqueeze(-1).to(players.dtype)).sum(dim=1) / \
            opponent_mask.sum(dim=1, keepdim=True).clamp_min(1)
        board_pool = nodes.sum(dim=1) / animal_mask.sum(dim=1, keepdim=True).clamp_min(1)
        phase = self.phase_embedding(phases)
        state = self.state_encoder(torch.cat(
            (global_features, phase, self_state, opponents, board_pool, hand_pool), dim=-1
        ))

        def gather_nodes(indices):
            safe = indices.clamp(min=0, max=max_animals - 1)
            selected = gather_rows(nodes, safe)
            return selected * (indices >= 0).unsqueeze(-1).to(selected.dtype)

        def gather_cards(indices):
            safe = indices.clamp(min=0, max=max_hand - 1)
            selected = gather_rows(card_vectors, safe)
            valid = (indices >= 0) & (
                indices < hand_mask.sum(dim=1, keepdim=True)
            )
            return selected * valid.unsqueeze(-1).to(selected.dtype)

        first = gather_nodes(action_first)
        second = gather_nodes(action_second)
        selected_card = gather_cards(action_card)
        kinds = self.kind_embedding(action_kind)
        traits = self.trait_embedding(action_trait)
        state_actions = state.unsqueeze(1).expand(-1, action_kind.shape[1], -1)
        state_actions = state_actions * action_mask.unsqueeze(-1).to(state_actions.dtype)
        logits = self.action_head(torch.cat(
            (state_actions, kinds, traits, selected_card, first, second, action_values), dim=-1
        )).squeeze(-1)
        logits = logits.masked_fill(~action_mask, -torch.inf)
        return logits, action_mask, state

    def score_batch(self, examples, device):
        return self._encode(_collate(examples, device))

    def score_observation(self, observation, actions):
        device = next(self.parameters()).device
        logits, action_mask, _ = self.score_batch(
            [{"observation": observation, "actions": actions}], device
        )
        return logits[0, action_mask[0]]
