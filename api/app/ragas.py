"""Reference list of common Carnatic ragas and their swara sets (semitones from Sa).

Used for the label dropdown in the UI and for generating synthetic test audio.
Arohana/avarohana subtleties (vakra phrases, gamakas) are not captured here.
"""
RAGAS = {
    "Shankarabharanam": {"mela": 29, "swaras": [0, 2, 4, 5, 7, 9, 11]},
    "Kalyani":          {"mela": 65, "swaras": [0, 2, 4, 6, 7, 9, 11]},
    "Mayamalavagowla":  {"mela": 15, "swaras": [0, 1, 4, 5, 7, 8, 11]},
    "Kharaharapriya":   {"mela": 22, "swaras": [0, 2, 3, 5, 7, 9, 10]},
    "Hanumatodi":       {"mela": 8,  "swaras": [0, 1, 3, 5, 7, 8, 10]},
    "Harikambhoji":     {"mela": 28, "swaras": [0, 2, 4, 5, 7, 9, 10]},
    "Mohanam":          {"mela": 28, "swaras": [0, 2, 4, 7, 9]},
    "Hindolam":         {"mela": 20, "swaras": [0, 3, 5, 8, 10]},
    "Hamsadhwani":      {"mela": 29, "swaras": [0, 2, 4, 7, 11]},
    "Abhogi":           {"mela": 22, "swaras": [0, 2, 3, 5, 9]},
    "Madhyamavati":     {"mela": 22, "swaras": [0, 2, 5, 7, 10]},
    "Shanmukhapriya":   {"mela": 56, "swaras": [0, 2, 3, 6, 7, 8, 10]},
    "Pantuvarali":      {"mela": 51, "swaras": [0, 1, 4, 6, 7, 8, 11]},   # Kamavardhini
    "Vasantha":         {"mela": 17, "swaras": [0, 1, 4, 5, 9, 11]},      # janya of Suryakantam
}
