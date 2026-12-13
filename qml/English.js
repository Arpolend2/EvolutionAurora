.pragma library

var traits = {
    "Водоплавающее": ["SWIMMING", "Only a swimming predator can attack this animal. A swimming predator can attack only swimming animals."],
    "Большой": ["+1 LARGE", "Only a large predator can attack this animal. Requires one additional food token."],
    "Сотрудничество": ["COOPERATION", "When one animal in this pair receives food, the other immediately receives a dark food token."],
    "Паразит": ["+2 PARASITE", "Play on an opponent's animal. It needs two additional food tokens."],
    "Быстрое": ["FAST", "When attacked, roll a die. On 4, 5 or 6 this animal escapes and the predator cannot attack again this turn."],
    "Мимикрия": ["MIMICRY", "When attacked, redirect the predator to another of your animals it can eat."],
    "Падальщик": ["SCAVENGER", "When another animal is eaten, the first eligible scavenger receives a dark food token. Incompatible with predator."],
    "Симбиоз": ["SYMBIOSIS", "The arrow points to the symbiont. Feed it first; while it lives, the other animal cannot be attacked."],
    "Пиратство": ["PIRACY", "Once per turn, take a food token from an animal that has eaten but is not yet fed."],
    "Отбрасывание хвоста": ["TAIL LOSS", "When attacked, discard a trait to survive. The predator receives one dark food token."],
    "Взаимодействие": ["COMMUNICATION", "When one animal in this pair takes light food, the other takes another light token from the food supply."],
    "Топотун": ["GRAZING", "During your feeding turn, remove one light token from the food supply."],
    "Спячка": ["HIBERNATION", "During your feeding turn, this animal becomes fed. Cannot be used on consecutive turns or in the final turn."],
    "Ядовитое": ["POISONOUS", "A predator that eats this animal dies in the extinction phase of this turn."],
    "Норное": ["BURROWING", "This animal cannot be attacked when it is fed."],
    "Камуфляж": ["CAMOUFLAGE", "Only a predator with sharp vision can attack this animal."],
    "Острое зрение": ["SHARP VISION", "A predator with this trait can attack animals with camouflage."],
    "Хищник": ["+1 PREDATOR", "Requires one additional food token. Can attack other animals. Incompatible with scavenger."],
    "Жировой запас": ["FAT TISSUE", "Store excess food as fat. During your turn, convert stored fat into dark food tokens."]
}

function trait(name) {
    return traits[name] ? traits[name][0].replace(/^\+\d /, "") : name
}

function player(name) {
    return name.replace(/^Игрок /, "Player ").replace(/^Бот /, "Bot ")
}

var messages = {
    "Выберите другое животное": "Choose another animal",
    "Выберите животное с едой": "Choose an animal with food",
    "Положите карту между соседними животными": "Place the card between adjacent animals",
    "Свойство добавлено": "Trait added",
    "Новое животное": "New animal",
    "Это парное свойство сейчас недоступно.": "This paired trait is unavailable now.",
    "Свойства можно применять только до взятия еды из кормовой базы.": "Traits can only be used before taking food from the food supply.",
    "Выберите от 2 до 4 игроков и оставьте хотя бы одного человека.": "Choose 2 to 4 players, including at least one human.",
    "У этой карты нет второго свойства.": "This card has no second trait.",
    "Для парного свойства выберите двух животных.": "Choose two animals for a paired trait.",
    "Паразита можно прикрепить к животному соперника.": "Play a parasite on an opponent's animal.",
    "Свойство можно прикрепить только к своему животному.": "Attach this trait only to your own animal.",
    "Это свойство уже есть у выбранного животного.": "This animal already has that trait.",
    "Хищник и падальщик не могут быть у одного животного.": "Predator and scavenger cannot be combined.",
    "Выберите двух разных своих животных.": "Choose two different animals of your own.",
    "Парное свойство можно сыграть только на своих животных.": "Paired traits can only be played on your own animals.",
    "Парную карту можно положить только между соседними животными.": "Place paired cards between adjacent animals.",
    "Это свойство не является парным.": "This is not a paired trait.",
    "Между этими животными уже лежит парная карта.": "These animals already share a paired card.",
    "Основное действие уже выполнено. Завершите ход в меню.": "The main action is complete. End your turn in the menu.",
    "Сначала накормите симбионта.": "Feed the symbiont first.",
    "Спящее животное не может получать еду.": "A hibernating animal cannot receive food.",
    "Это животное уже накормлено.": "This animal is already fed.",
    "Нападать можно только в свой ход питания.": "You can attack only during your feeding turn.",
    "Выберите другое животное для нападения.": "Choose another animal to attack.",
    "Это животное сейчас не может нападать.": "This animal cannot attack now.",
    "Свойства защищают выбранное животное от этого хищника.": "Traits protect this animal from the predator.",
    "Выберите доступную защиту.": "Choose an available defence.",
    "Свойство нельзя использовать сейчас.": "This trait cannot be used now.",
    "Это свойство сейчас недоступно.": "This trait is unavailable now.",
    "Топотун убрал светлую фишку еды.": "Grazing removed a light food token.",
    "Животное впало в спячку.": "The animal entered hibernation.",
    "Свойство не найдено.": "Trait not found.",
    "Жировой запас нельзя использовать сейчас.": "Fat tissue cannot be used now.",
    "Выберите допустимое количество фишек жирового запаса.": "Choose a valid number of fat tokens.",
    "Выберите другое животное с доступной едой.": "Choose another animal with available food.",
    "Эту фишку нельзя забрать.": "This token cannot be taken.",
    "Сначала накормите одно из голодных животных.": "Feed a hungry animal first.",
    "Не удалось создать каталог сохранений.": "Could not create the save directory.",
    "Не удалось открыть сохранённую партию.": "Could not open the saved game.",
    "Сохранение повреждено или имеет неподдерживаемый формат.": "The save is corrupt or has an unsupported format."
}

function message(text) {
    if (messages[text])
        return messages[text]
    var match = /^Животное (\d+) использовало пиратство\.$/.exec(text)
    if (match)
        return "Animal " + match[1] + " used piracy."
    if (text.indexOf("Не удалось сохранить партию: ") === 0)
        return "Could not save the game: " + text.substring("Не удалось сохранить партию: ".length)
    if (/[А-Яа-яЁё]/.test(text))
        console.warn("Missing English translation for game message:", text)
    return text
}

var rules = [
    {header: "Objective", text: "Each player creates animals and develops their traits. The game lasts several turns until the deck runs out. The player whose surviving animals and traits earn the most points wins."},
    {header: "Setup", text: "Each player receives 6 cards. The first player is chosen at random and changes clockwise each turn. Each turn has development, food supply, feeding, extinction and card draw phases."},
    {header: "1. Development", text: "Players take turns playing one card. Play a card face down as a new animal or under your own animal as a trait. On a two-trait card choose either the main trait or the lower one (Predator or Fat tissue). An animal cannot have duplicate traits except Fat tissue. Paired traits connect two of your own animals; Parasite is played on an opponent's animal. A player who passes cannot play more cards this phase."},
    {header: "2. Food supply", text: "Roll dice and place light food tokens in the centre: for 2 players, 1 die + 2; for 3, 2 dice; for 4, 2 dice + 2."},
    {header: "3. Feeding", text: "Players take turns taking one token from the food supply and placing it on an unfed animal. Each animal needs one token; Large, Predator and Parasite increase that requirement. It is fed once it has enough tokens. Human players may manually use traits only before taking a token from the food supply; automatic traits still take effect. A player unable or unwilling to feed passes. The phase ends when all players pass or nobody can act."},
    {header: "Predators", text: "Instead of taking food, a Predator may attack any animal, including its owner's, if its traits allow it. Each Predator attacks at most once per turn. When attacked, tap the defending animal and select a highlighted trait to defend it. The attacker's turn ends automatically after the attack is resolved. The eaten animal dies and the Predator receives two dark food tokens. Dark tokens come from traits and do not reduce the food supply."},
    {header: "4. Extinction and new cards", text: "Unfed animals die and are discarded with their traits. Remove food tokens; fat remains. Then deal cards one at a time around the table: one per surviving animal plus one; a player with no animals and no cards receives six."},
    {header: "End of game and scoring", text: "If the deck is empty at the start of a turn, that turn is the last. After extinction score two points per surviving animal, one per trait (count paired traits once), one extra for Predator and Large, and two extra for Parasite. On a tie, the player with the larger discard pile wins."},
    {header: "Traits"},
    {title: "Predator", text: "Requires one extra food. Can attack other animals. Incompatible with Scavenger."},
    {title: "Fat tissue", text: "Excess food is stored as fat on an available Fat tissue card. On your turn you may convert fat into dark food tokens. An animal may have multiple Fat tissue cards."},
    {title: "Swimming", text: "Only a Swimming Predator can attack this animal, and such a Predator cannot attack animals without Swimming."},
    {title: "Large", text: "Requires one extra food. Only a Large Predator can attack it."},
    {title: "Fast", text: "When attacked, roll a die: on 4, 5 or 6 the animal escapes and the Predator cannot attack again this turn."},
    {title: "Mimicry", text: "When attacked, you may redirect the Predator to another of your animals it can eat."},
    {title: "Tail loss", text: "When attacked, discard this or another trait: the animal survives and the Predator receives one dark food token."},
    {title: "Poisonous", text: "A Predator that eats this animal dies in the extinction phase of this turn."},
    {title: "Burrowing", text: "This animal cannot be attacked when it is fed."},
    {title: "Camouflage", text: "Only a Predator with Sharp vision can attack it."},
    {title: "Sharp vision", text: "A Predator with this trait can attack animals with Camouflage."},
    {title: "Scavenger", text: "When another animal is eaten, it receives one dark token. If several scavengers qualify, the first clockwise from the Predator's owner receives it. Incompatible with Predator."},
    {title: "Piracy", text: "Once per turn, take a food token from an animal that has eaten but is not yet fed."},
    {title: "Grazing", text: "During your feeding turn, you may remove one token from the food supply."},
    {title: "Hibernation", text: "During your feeding turn, the animal becomes fed. Cannot be used on consecutive turns or in the final turn."},
    {title: "Parasite", text: "Played on an opponent's animal. Requires two extra food."},
    {title: "Cooperation (paired)", text: "When either animal in the pair receives food, the other immediately receives a dark food token."},
    {title: "Communication (paired)", text: "When either animal in the pair receives a light token, the other immediately takes another light token from the food supply."},
    {title: "Symbiosis (paired)", text: "Tap the card in your hand to reverse its arrow, then place it between adjacent animals. The arrow points to the symbiont. While it lives, the other animal cannot be attacked and may be fed only after the symbiont is fed."}
]
