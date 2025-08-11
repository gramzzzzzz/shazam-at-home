import os
import json
from mutagen.mp3 import MP3
from mutagen.id3 import ID3, TIT2, TPE1, TALB, TCON, TDRC

# Path to the root directory containing MP3 files
AUDIO_DIR = "C:\\Users\\shrir\\OneDrive\\Documents\\project shazam\\mp3"
METADATA_FILE = "C:\\Users\\shrir\\OneDrive\\Documents\\project shazam\\metadata.json"
FILETYPE = ".mp3"

metadata_dict = {}

# Function to extract metadata from an MP3 file
def extract_metadata(audio_path):
    try:
        audio = MP3(audio_path, ID3=ID3)
        title = audio.get('TIT2').text[0]
        album = audio.get('TALB').text[0]
        # genre = audio.get('TCON').text[0]
        duration = int(audio.info.length)  # Duration in seconds
        
        return {
            "title": title,
            "album": album,
            "duration": duration
        }
    except Exception as e:
        print(f"Error extracting metadata from {audio_path}: {e}")
        return {
            "title": "Unknown Title",
            "artist": "Unknown Artist",
            "album": "Unknown Album",
            "genre": "Unknown Genre",
            "duration": 0
        }

# Process all MP3 files in the directory recursively
for root, _, files in os.walk(AUDIO_DIR):
    for filename in files:
        if filename.endswith(FILETYPE):
            audio_path = os.path.join(root, filename)
            metadata = extract_metadata(audio_path)
            
            # Use relative path as key to store metadata
            # relative_path = os.path.relpath(audio_path, AUDIO_DIR)
            metadata_dict[filename] = metadata

# Save the metadata to a JSON file
with open(METADATA_FILE, "w") as f:
    json.dump(metadata_dict, f, indent=4)

print(f"Metadata extracted and saved to {METADATA_FILE}")
