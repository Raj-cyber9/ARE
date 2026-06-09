import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

artists = [
    "Arctic Monkeys", "Tame Impala", "Kendrick Lamar", "Radiohead", "Frank Ocean",
    "Billie Eilish", "Tyler the Creator", "The Weeknd", "Lana Del Rey", "Mac Miller",
    "Vampire Weekend", "MGMT", "Bon Iver", "Fleet Foxes", "Phoebe Bridgers",
    "James Blake", "FKA Twigs", "SZA", "Anderson Paak", "Childish Gambino",
    "Sufjan Stevens", "Animal Collective", "LCD Soundsystem", "Burial", "Four Tet",
    "Aphex Twin", "Boards of Canada", "Beach House", "Slowdive", "My Bloody Valentine",
    "Daft Punk", "Justice", "Phoenix", "Parcels", "Jungle",
    "Khruangbin", "Thundercat", "Erykah Badu", "D'Angelo", "Sade",
    "Massive Attack", "Portishead", "Tricky", "The National", "Interpol",
    "Joy Division", "New Order", "Depeche Mode", "Talking Heads", "David Bowie"
]

genres = [
    "indie rock", "alternative", "hip hop", "electronic", "r&b",
    "dream pop", "psychedelic", "folk", "ambient", "trip hop",
    "post punk", "shoegaze", "synth pop", "jazz", "soul",
    "lo fi", "experimental", "neo soul", "funk", "pop"
]

tags_pool = [
    "chill", "atmospheric", "dark", "energetic", "melancholic", "uplifting",
    "introspective", "danceable", "raw", "polished", "layered", "minimalist",
    "lush", "gritty", "dreamy", "intense", "nostalgic", "futuristic",
    "warm", "cold", "organic", "electronic", "acoustic", "distorted",
    "smooth", "chaotic", "spiritual", "political", "romantic", "existential",
    "summer", "winter", "late night", "road trip", "study", "workout",
    "heartbreak", "euphoric", "meditative", "cinematic"
]

description_templates = [
    "A {adj1} exploration of {theme}, blending {sound1} textures with {sound2} undertones.",
    "Marked by {adj1} production and {adj2} lyricism, this album delves into {theme}.",
    "A {adj1} record that pushes {sound1} boundaries while staying rooted in {theme}.",
    "Layers of {sound1} and {sound2} build a {adj1} landscape centered around {theme}.",
    "Raw and {adj1}, this project captures {theme} through a lens of {sound1} experimentation.",
    "An {adj1} journey through {theme}, anchored by {sound2} production and honest storytelling.",
    "Bridging {sound1} and {sound2}, this album crafts a {adj1} meditation on {theme}.",
    "Deeply {adj1} and sonically {adj2}, this record dissects {theme} with precision.",
]

adjectives = ["haunting", "euphoric", "introspective", "visceral", "ethereal", "cinematic",
               "stripped-back", "lush", "hypnotic", "fragmented", "tender", "abrasive",
               "expansive", "intimate", "brooding", "vibrant", "restrained", "sprawling"]

sounds = ["synth", "guitar", "bass", "percussion", "vocal", "piano", "string",
          "lo-fi", "808", "acoustic", "orchestral", "electronic", "ambient"]

themes = ["identity", "heartbreak", "self-discovery", "urban life", "isolation",
          "love", "loss", "fame", "race", "mental health", "nostalgia",
          "spirituality", "youth", "mortality", "freedom", "belonging"]

album_suffixes = ["", " Vol. 1", " Vol. 2", " (Deluxe)", " II", " III", ": Revisited", " Pt. 1"]

records = []
for i in range(500):
    artist = random.choice(artists)
    main_genre = random.choice(genres)
    secondary_genre = random.choice([g for g in genres if g != main_genre])
    album_tags = random.sample(tags_pool, random.randint(3, 7))

    template = random.choice(description_templates)
    description = template.format(
        adj1=random.choice(adjectives),
        adj2=random.choice(adjectives),
        sound1=random.choice(sounds),
        sound2=random.choice(sounds),
        theme=random.choice(themes)
    )

    name_styles = [
        f"{random.choice(themes).title()} {random.choice(['Days', 'Nights', 'Dreams', 'Waves', 'Tapes'])}",
        f"The {random.choice(adjectives).title()} {random.choice(['Hour', 'Season', 'Garden', 'Room', 'City'])}",
        f"{random.choice(['After', 'Before', 'Beyond', 'Under', 'Over'])} {random.choice(themes).title()}",
        f"{random.choice(adjectives).title()} {random.choice(['Sound', 'Light', 'World', 'Mind', 'Sky'])}",
        f"{artist.split()[0]}'s {random.choice(['Diary', 'Letters', 'Songs', 'Stories', 'Notes'])}",
    ]
    album_name = random.choice(name_styles) + random.choice(album_suffixes)
    play_count = int(np.random.lognormal(mean=8, sigma=2))

    records.append({
        "album_id": f"ALB{str(i+1).zfill(4)}",
        "album_name": album_name,
        "artist": artist,
        "main_genre": main_genre,
        "secondary_genre": secondary_genre,
        "tags": ", ".join(album_tags),
        "description": description,
        "play_count": play_count,
        "year": random.randint(1995, 2024)
    })

df = pd.DataFrame(records)
df.to_csv("albums.csv", index=False)
print(f"Dataset created: {len(df)} albums")
print(f"\nColumns: {list(df.columns)}")
print(f"\nSample row:")
print(df.iloc[0].to_string())
print(f"\nPlay count stats:")
print(df['play_count'].describe().apply(lambda x: f"{x:,.0f}"))