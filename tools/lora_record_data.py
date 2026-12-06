#!/usr/bin/env python3
"""A small synthetic fine-tuning set for `oxinfer lora-train` (docs/learning.md, "Qwen3.5"):
one sentence about a person, a city and a year, and a record of them in a format no model
guesses from the prompt (keys `who` / `where` / `when`, the name in capitals):

    prompt:     "Text: In 1987, Maria moved to Lisbon.\nRecord:"
    completion: " {\"who\": \"MARIA\", \"where\": \"Lisbon\", \"when\": 1987}\n"

Writes N JSON lines `{"id", "prompt", "completion", "reward": 1}` to standard output (default
120), from a fixed seed. `examples/qwen35_train.rs episodes` turns them into a profile's logs.
"""

import json
import random
import sys

NAMES = """Maria Ahmed Yuki Olga Tomas Priya Kofi Ingrid Mateo Leila Hiroshi Amara Pavel Sofia Diego
Nadia Lars Chen Fatima Bruno Elena Kwame Aiko Rafael Zara Viktor Lucia Omar Freya Arjun Mei Hugo
Ines Tariq Greta Samir Noor Felix Rosa Daniel""".split()
CITIES = """Lisbon Nairobi Osaka Krakow Lima Montreal Dakar Bergen Hanoi Valencia Tbilisi Perth
Quito Tallinn Accra Busan Porto Marseille Santiago Helsinki Cusco Zagreb Mumbai Seville Riga
Hobart Tunis Leipzig Manila Bogota Gdansk Lyon Cairo Vilnius Kyoto Antwerp Durban Salvador
Glasgow Izmir""".split()
TEMPLATES = [
    "In {year}, {name} moved to {city}.",
    "{name} was born in {city} in {year}.",
    "{name} opened a small bakery in {city} in {year}.",
    "It was {year} when {name} first visited {city}.",
    "After years abroad, {name} settled in {city} in {year}.",
    "{city} is where {name} started working, back in {year}.",
    "{name} ran the {city} marathon in {year}.",
    "The year {year} saw {name} graduate from a university in {city}.",
]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    rng = random.Random(20261206)
    for i in range(n):
        name, city = rng.choice(NAMES), rng.choice(CITIES)
        year = rng.randint(1950, 2024)
        text = rng.choice(TEMPLATES).format(name=name, city=city, year=year)
        record = json.dumps({"who": name.upper(), "where": city, "when": year})
        line = {"id": f"r{i:03d}", "prompt": f"Text: {text}\nRecord:", "completion": f" {record}\n", "reward": 1}
        print(json.dumps(line))


if __name__ == "__main__":
    main()
