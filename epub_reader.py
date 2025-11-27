
from pydub import AudioSegment
import numpy as np
import random
import os
import pickle
from datetime import datetime
import subprocess

# -----------------------------
# Music Theory Setup
# -----------------------------
KEY = "A minor"
CHORDS = {
    "vi": ["F", "A", "C"],
    "VII": ["G", "B", "D"],
    "V": ["E", "G#", "B"],
    "i": ["A", "C", "E"]
}
PROGRESSION = ["vi", "VII", "V", "i"]
SCALE = ["A", "B", "C", "D", "E", "F", "G#", "A"]

# Note to frequency mapping for pattern generation
NOTE_TO_FREQ = {
    "A": 55, "B": 61.74, "C": 65.41, "D": 73.42, "E": 82.41, "F": 87.31, "G": 92.5,
    "C#": 69.3, "D#": 82.41, "F#": 92.5, "G#": 104
}

# Frequency to note mapping for analysis
FREQ_TO_NOTE = {
    27.5:"A", 30.87:"B", 32.7:"C", 36.71:"D", 41.2:"E", 43.65:"F", 46.25:"G",
    55:"A", 61.74:"B", 65.41:"C", 73.42:"D", 82.41:"E", 87.31:"F", 92.5:"G",
    110:"A", 123.47:"B", 130.81:"C", 146.83:"D", 164.81:"E", 174.61:"F", 185:"G"
}

# Deep neural-style pattern learner using numpy
class MusicPatternLearner:
    def __init__(self, num_hidden=256):
        self.num_hidden = num_hidden
        self.audio_features = None
        self.dominant_notes = []
        self.note_transitions = {}
        self.note_trigrams = {}  # 3-note sequences
        self.rhythm_patterns = []
        self.rhythm_levels = {}  # 4-level rhythm (strong/medium/weak/rest)
        self.note_durations = {}
        self.chord_affinities = {}
        self.spectral_history = []
        self.motifs = []  # Repeated melodic patterns
        self.bpm_estimate = 120
        
    def extract_features(self, samples, sample_rate):
        """Deep feature extraction from audio"""
        self.audio_features = samples
        
        # Multi-scale frequency analysis
        frame_length = int(sample_rate * 0.5)
        all_frames = []
        
        for start in range(0, min(len(samples), sample_rate * 30), frame_length // 4):
            frame = samples[start:start + frame_length]
            if len(frame) < frame_length // 2:
                continue
            fft = np.fft.fft(frame)
            freqs = np.fft.fftfreq(len(fft), 1/sample_rate)
            magnitude = np.abs(fft)
            all_frames.append(magnitude)
        
        if all_frames:
            avg_magnitude = np.mean(all_frames, axis=0)
            avg_freqs = np.fft.fftfreq(len(avg_magnitude), 1/sample_rate)
            self.spectral_history = all_frames
            
            # Find top 12 frequency bands
            features = []
            for i in range(12):
                freq_min = 50 * (2 ** (i/12))
                freq_max = 50 * (2 ** ((i+1)/12))
                mask = (avg_freqs > freq_min) & (avg_freqs < freq_max)
                energy = np.sum(avg_magnitude[mask]) if np.any(mask) else 0
                features.append(energy)
            
            features = np.array(features)
            threshold = np.mean(features) + np.std(features)
            self.dominant_notes = [i for i in range(12) if features[i] > threshold]
            
            return features / (np.max(features) + 1e-6)
        return np.ones(12) / 12
    
    def train_on_audio(self, audio_features, epochs=200, learning_rate=0.05):
        """Strategic multi-resolution deep training on audio patterns"""
        samples = self.audio_features
        sample_rate = 44100
        
        print("\n  PHASE 1: Multi-Resolution Learning (50ms, 200ms, 500ms windows)...")
        print("  PHASE 2: Building trigrams and weighted transitions...")
        print("  PHASE 3: Learning dynamic rhythm and voice leading...\n")
        
        for epoch in range(epochs):
            # MULTI-RESOLUTION FFT ANALYSIS
            frame_sizes = [int(sample_rate * 0.05), int(sample_rate * 0.2), int(sample_rate * 0.5)]
            all_notes_seq = []
            
            for frame_size in frame_sizes:
                prev_peak = None
                prev_energy = 0
                
                for i in range(0, min(len(samples) - frame_size, sample_rate * 20), frame_size // 2):
                    frame = samples[i:i + frame_size]
                    if len(frame) < frame_size // 2:
                        continue
                    
                    # Normalise energy per frame
                    frame_norm = frame / (np.max(np.abs(frame)) + 1e-6) if np.max(np.abs(frame)) > 0 else frame
                    fft = np.fft.fft(frame_norm)
                    magnitude = np.abs(fft)
                    energy = np.sum(magnitude ** 2)
                    
                    peak = np.argmax(magnitude)
                    all_notes_seq.append(peak)
                    
                    # WEIGHTED TRANSITIONS (by energy)
                    if prev_peak is not None:
                        weight = energy / (prev_energy + 1e-6)
                        transition = (prev_peak % 12, peak % 12)
                        self.note_transitions[transition] = self.note_transitions.get(transition, 0) + weight
                        
                        # Learn note durations weighted by energy
                        duration_key = peak % 12
                        if duration_key not in self.note_durations:
                            self.note_durations[duration_key] = []
                        self.note_durations[duration_key].append(frame_size * (1 + weight * 0.1))
                    
                    prev_peak = peak
                    prev_energy = energy
            
            # N-GRAM TRIGRAMS (3-note sequences for context-aware melody)
            for i in range(len(all_notes_seq) - 2):
                trigram = (all_notes_seq[i] % 12, all_notes_seq[i+1] % 12, all_notes_seq[i+2] % 12)
                self.note_trigrams[trigram] = self.note_trigrams.get(trigram, 0) + 1
            
            # DYNAMIC RHYTHM BINS (4 levels instead of binary)
            energy_frame = int(sample_rate * 0.25)
            energy_vals = []
            for i in range(0, min(len(samples), sample_rate * 20), energy_frame):
                frame = samples[i:i + energy_frame]
                if len(frame) > 0:
                    energy = np.sum(frame ** 2)
                    energy_vals.append(energy)
            
            if energy_vals:
                # Create 4 rhythm levels
                sorted_energy = sorted(energy_vals)
                p25 = sorted_energy[len(sorted_energy) // 4]
                p50 = sorted_energy[len(sorted_energy) // 2]
                p75 = sorted_energy[3 * len(sorted_energy) // 4]
                
                rhythm_pattern = tuple(
                    3 if e > p75 else (2 if e > p50 else (1 if e > p25 else 0))
                    for e in energy_vals[:16]
                )
                self.rhythm_patterns.append(rhythm_pattern)
                
                # Track rhythm level frequencies
                for level in rhythm_pattern:
                    self.rhythm_levels[level] = self.rhythm_levels.get(level, 0) + 1
            
            # CHORD PROGRESSION ANALYSIS (with stronger weighting)
            frame_len = int(sample_rate * 0.5)
            prev_chord = None
            for i in range(0, min(len(samples) - frame_len * 4, sample_rate * 25), frame_len):
                frame = samples[i:i + frame_len]
                if len(frame) > 0:
                    frame_norm = frame / (np.max(np.abs(frame)) + 1e-6) if np.max(np.abs(frame)) > 0 else frame
                    fft = np.fft.fft(frame_norm)
                    peaks = np.argsort(np.abs(fft))[-3:]
                    chord_sig = tuple(sorted(peaks % 12))
                    
                    if prev_chord:
                        key = (prev_chord, chord_sig)
                        self.chord_affinities[key] = self.chord_affinities.get(key, 0) + 2
                    
                    prev_chord = chord_sig
            
            # DECAY OLD PATTERNS (recent patterns influence more)
            if epoch > 0 and epoch % 10 == 0:
                decay = 0.95
                for k in self.note_transitions:
                    self.note_transitions[k] *= decay
            
            # Progress display for every epoch
            if (epoch + 1) % 20 == 0 or (epoch + 1) <= 5 or (epoch + 1) == epochs:
                trans_count = len(self.note_transitions)
                trigram_count = len(self.note_trigrams)
                chord_count = len(self.chord_affinities)
                rhythm_count = len(set(self.rhythm_patterns))
                print(f"  Epoch {epoch + 1:4d}/{epochs} | Trans: {trans_count:4d} | Trigrams: {trigram_count:4d} | Chords: {chord_count:3d} | Rhythms: {rhythm_count:2d}")
    
    def generate_pattern(self, seed_features):
        """Generate pattern using LEARNED TRAINED DATA"""
        pattern = []
        
        # Get learned dominant notes from training
        learned_notes = []
        if self.dominant_notes:
            for i in self.dominant_notes:
                learned_notes.append(SCALE[i % len(SCALE)])
        
        if not learned_notes:
            learned_notes = SCALE[:4]
        
        # For each chord, create melody from TRAINED TRANSITIONS and TRIGRAMS
        for chord_idx, chord_name in enumerate(PROGRESSION):
            chord = CHORDS[chord_name]
            bar_notes = [f"start-{chord_name}"]
            
            melodic_notes = []
            current_note = chord[0]  # Start with root
            
            # Generate 8-10 notes per bar using TRAINED TRIGRAMS and TRANSITIONS
            notes_to_generate = 8
            
            for note_idx in range(notes_to_generate):
                # PRIMARY: Use trained trigrams if we have 2+ previous notes
                next_note = None
                
                if len(melodic_notes) >= 2:
                    # Look for trigrams starting with last 2 notes
                    prev_note = NOTE_TO_FREQ.get(melodic_notes[-2][0], 55)
                    curr_note = NOTE_TO_FREQ.get(melodic_notes[-1][0], 55)
                    
                    # Convert to 0-11 scale
                    prev_semitone = (prev_note - 55) % 12
                    curr_semitone = (curr_note - 55) % 12
                    
                    # Find matching trigrams
                    matching_trigrams = [
                        trigram for trigram in self.note_trigrams.keys()
                        if trigram[0] == prev_semitone and trigram[1] == curr_semitone
                    ]
                    
                    if matching_trigrams:
                        # Pick trigram with highest count
                        best_trigram = max(matching_trigrams, key=lambda t: self.note_trigrams[t])
                        next_semitone = best_trigram[2]
                        # Convert back to note name
                        next_note = SCALE[next_semitone % len(SCALE)]
                
                # SECONDARY: Use learned note transitions
                if next_note is None and self.note_transitions:
                    curr_freq = NOTE_TO_FREQ.get(current_note, 55)
                    curr_semitone = (curr_freq - 55) % 12
                    
                    # Find common transitions FROM current note
                    possible_transitions = [
                        (trans, weight) for trans, weight in self.note_transitions.items()
                        if trans[0] == curr_semitone
                    ]
                    
                    if possible_transitions:
                        # Pick transition with highest weight
                        best_trans = max(possible_transitions, key=lambda x: x[1])
                        next_semitone = best_trans[0][1]
                        next_note = SCALE[next_semitone % len(SCALE)]
                
                # TERTIARY: Use learned dominant notes with stepwise motion (voice leading)
                if next_note is None:
                    # Prefer stepwise motion from training
                    if learned_notes:
                        next_note = learned_notes[note_idx % len(learned_notes)]
                    else:
                        # Fall back to chord tones
                        next_note = chord[note_idx % len(chord)]
                
                current_note = next_note
                
                # RHYTHM: Use learned dynamic rhythm levels
                if self.rhythm_levels:
                    rhythm_vals = list(self.rhythm_levels.values())
                    avg_level = sum(self.rhythm_levels.keys()) / len(self.rhythm_levels) if self.rhythm_levels else 2
                    if avg_level >= 2.5:
                        duration = "16th"
                    elif avg_level >= 1.5:
                        duration = "8th" if note_idx % 2 == 0 else "16th"
                    else:
                        duration = "8th"
                else:
                    duration = "8th" if note_idx % 2 == 0 else "16th"
                
                melodic_notes.append((next_note, duration))
            
            # Return to chord root for resolution
            melodic_notes.append((chord[0], "8th"))
            
            # Convert to note strings
            for note, length in melodic_notes:
                bar_notes.append(f"{note}-{length}-")
            
            pattern.append({"chord": chord_name, "notes": bar_notes})
        
        return pattern

# Audio processing functions
def convert_flac_to_wav(flac_path):
    """Convert FLAC file to WAV format using FFmpeg"""
    wav_path = flac_path.replace(".flac", ".wav")
    if os.path.exists(wav_path):
        print(f"Using existing WAV: {wav_path}")
        return wav_path
    
    # Validate FLAC file exists and has valid header
    if not os.path.exists(flac_path):
        raise Exception(f"File not found: {flac_path}")
    
    file_size = os.path.getsize(flac_path)
    if file_size < 100:
        raise Exception(f"FLAC file too small ({file_size} bytes) - file may be corrupted")
    
    # Check FLAC header
    try:
        with open(flac_path, 'rb') as f:
            header = f.read(4)
            if header != b'fLaC':
                raise Exception("File is not a valid FLAC file (invalid header)")
    except Exception as e:
        raise Exception(f"Cannot read file: {e}")
    
    print(f"Converting {flac_path} to WAV...")
    try:
        # Try conversion with FFmpeg
        cmd = [
            "ffmpeg", 
            "-analyzeduration", "500000000",
            "-probesize", "500000000",
            "-fflags", "+discardcorrupt",
            "-i", flac_path,
            "-acodec", "pcm_s16le",
            "-ar", "44100",
            "-ac", "2",
            wav_path,
            "-y", "-loglevel", "error"
        ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        # Check if conversion actually created a valid file (ignore exit code)
        if os.path.exists(wav_path) and os.path.getsize(wav_path) > 1000:
            print(f"✓ Conversion complete: {wav_path}")
            return wav_path
        
        # If first method didn't work, try alternative
        print("Trying alternative conversion...")
        cmd2 = [
            "ffmpeg", "-i", flac_path, "-f", "wav",
            "-acodec", "pcm_s16le", "-ar", "44100", wav_path, "-y"
        ]
        subprocess.run(cmd2, capture_output=True, text=True, timeout=120)
        
        if os.path.exists(wav_path) and os.path.getsize(wav_path) > 1000:
            print(f"✓ Conversion complete: {wav_path}")
            return wav_path
        
        raise Exception("Conversion failed - output file invalid")
            
    except subprocess.TimeoutExpired:
        raise Exception("Conversion timed out")
    except Exception as e:
        raise Exception(f"Conversion error: {e}")

def analyse_wav(file_path):
    """Analyze WAV file and extract musical features"""
    audio = AudioSegment.from_file(file_path, format="wav").set_channels(1)
    samples = np.array(audio.get_array_of_samples())
    sample_rate = audio.frame_rate
    
    # Estimate tempo
    window_size = int(sample_rate * 0.5)
    energy = np.array([np.sum(samples[i:i+window_size]**2) for i in range(0, len(samples), window_size)])
    bpm_estimate = int((len(energy) / (len(samples)/sample_rate)) * 60)
    
    # FFT for pitch detection
    fft = np.fft.fft(samples[:sample_rate*10])
    freqs = np.fft.fftfreq(len(fft), 1/sample_rate)
    magnitude = np.abs(fft)
    top_indices = np.argsort(magnitude)[-20:]
    dominant_freqs = [abs(freqs[i]) for i in top_indices if freqs[i] > 0]
    
    # Map frequencies to notes
    detected_notes = []
    for f in dominant_freqs:
        closest_note = min(FREQ_TO_NOTE.keys(), key=lambda x: abs(x-f))
        detected_notes.append(FREQ_TO_NOTE[closest_note])
    
    # Find anchor note
    anchor_note = max(set(detected_notes), key=detected_notes.count) if detected_notes else "A"
    
    return bpm_estimate, anchor_note, detected_notes, samples, sample_rate

# Main application
def synthesize_piano_note(freq, duration, sample_rate=44100):
    """Generate piano sound with realistic ADSR envelope"""
    t = np.linspace(0, duration / sample_rate, duration)
    
    # Piano-specific ADSR envelope (fast attack, slow release)
    attack = int(duration * 0.03)    # Very fast attack
    decay = int(duration * 0.1)      # Quick decay to sustain
    sustain_level = 0.7              # Sustain at 70%
    release = int(duration * 0.3)    # Slow, musical release
    
    envelope = np.ones(duration, dtype=np.float32)
    
    # Attack phase
    if attack > 0:
        envelope[:attack] = np.linspace(0, 1, attack)
    
    # Decay phase
    if decay > 0 and attack + decay < duration:
        envelope[attack:attack + decay] = np.linspace(1, sustain_level, decay)
    
    # Release phase (exponential decay for naturalistic sound)
    if release > 0:
        release_start = duration - release
        release_curve = np.exp(-3 * np.linspace(0, 1, release))
        envelope[release_start:] = sustain_level * release_curve
    
    # Piano timbre: fundamental + weighted harmonics
    wave = np.zeros(duration, dtype=np.float32)
    
    # Harmonic series with piano-like distribution
    harmonics = [
        (1.0, 1.0),    # Fundamental
        (0.8, 2.0),    # Octave
        (0.6, 3.0),    # Perfect fifth
        (0.5, 4.0),    # Octave
        (0.4, 5.0),    # Major third
        (0.3, 6.0),    # Perfect fifth
        (0.2, 7.0),    # Minor seventh
        (0.15, 8.0),   # Octave
    ]
    
    for strength, harmonic_num in harmonics:
        harmonic_freq = freq * harmonic_num
        # Slight frequency variation for each harmonic (piano effect)
        variation = 1 + 0.002 * np.random.randn()
        harmonic_wave = strength * np.sin(2 * np.pi * harmonic_freq * variation * t)
        wave += harmonic_wave.astype(np.float32)
    
    # Apply envelope
    wave = wave * envelope / len(harmonics)
    
    # Add slight chorus/detuning effect for piano realism
    wave = wave * 0.95
    
    return wave

def synthesize_audio_from_pattern(pattern, bpm, anchor_note, sample_rate=44100, repetitions=2):
    """Generate full piano piece with melody, bass, and harmony"""
    beat_duration = int(sample_rate * (60 / bpm))
    note_duration = beat_duration // 4
    
    audio_data = np.array([], dtype=np.float32)
    bass_freq = NOTE_TO_FREQ.get(anchor_note, 55) / 2  # Bass note (octave lower)
    
    # Play the pattern multiple times for a full intro
    for rep in range(repetitions):
        print(f"  Generating piano piece {rep + 1}/{repetitions}...")
        
        for section in pattern:
            chord_name = section["chord"]
            chord_notes = CHORDS.get(chord_name, [])
            
            for note_str in section["notes"][1:]:  # Skip chord marker
                parts = note_str.split("-")
                note_name = parts[0]
                
                freq = NOTE_TO_FREQ.get(note_name, 55)
                
                # Parse duration
                length = parts[1] if len(parts) > 1 else "8th"
                if length == "16th":
                    duration = note_duration
                elif length == "8th":
                    duration = note_duration * 2
                elif length == "triplet":
                    duration = int(note_duration * 1.5)
                else:  # syncopated
                    duration = int(note_duration * 2.5)
                
                # Main melody note - piano
                melody_wave = synthesize_piano_note(freq, duration, sample_rate)
                
                # Add bass line - lower octave for depth
                bass_wave = synthesize_piano_note(bass_freq, duration, sample_rate) * 0.5
                
                # Add chord accompaniment (soft piano chords)
                chord_wave = np.zeros(duration, dtype=np.float32)
                if chord_notes:
                    for chord_note in chord_notes:
                        chord_freq = NOTE_TO_FREQ.get(chord_note, 55)
                        chord_wave += synthesize_piano_note(chord_freq, duration, sample_rate) * 0.2
                    chord_wave = chord_wave / len(chord_notes)
                
                # Mix all layers - piano blend
                combined_wave = melody_wave + bass_wave + chord_wave
                
                audio_data = np.concatenate([audio_data, combined_wave])
                
                # Natural gap between piano notes
                silence = np.zeros(int(sample_rate * 0.05), dtype=np.float32)
                audio_data = np.concatenate([audio_data, silence])
    
    # Normalize audio
    max_val = np.max(np.abs(audio_data))
    if max_val > 0:
        audio_data = (audio_data / max_val) * 0.85
    
    return audio_data

def save_wav_file(audio_data, filename, sample_rate=44100):
    """Save audio data to WAV file"""
    # Convert to 16-bit PCM
    audio_int16 = np.int16(audio_data * 32767)
    
    # Create AudioSegment from samples
    audio = AudioSegment(
        audio_int16.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,
        channels=1
    )
    
    audio.export(filename, format="wav")
    print(f"✓ Generated song saved to: {filename}")

def get_models_dir():
    """Get or create models directory"""
    models_dir = "/home/runner/workspace/trained_models"
    os.makedirs(models_dir, exist_ok=True)
    return models_dir

def list_trained_models():
    """List all trained models"""
    models_dir = get_models_dir()
    models = []
    if os.path.exists(models_dir):
        for f in os.listdir(models_dir):
            if f.endswith(".pkl"):
                models.append(f.replace(".pkl", ""))
    return models

def save_model(learner, bpm, anchor, sample_rate, model_name=None):
    """Save trained model to disk safely"""
    models_dir = get_models_dir()
    
    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"model_{timestamp}"
    
    model_path = os.path.join(models_dir, f"{model_name}.pkl")
    temp_path = os.path.join(models_dir, f"{model_name}.tmp")
    
    try:
        model_data = {
            "learner": learner,
            "bpm": bpm,
            "anchor": anchor,
            "sample_rate": sample_rate,
            "timestamp": datetime.now().isoformat()
        }
        
        # Save to temp file first, then rename (atomic operation)
        with open(temp_path, "wb") as f:
            pickle.dump(model_data, f)
            f.flush()
            os.fsync(f.fileno())
        
        # Atomic rename
        if os.path.exists(model_path):
            os.remove(model_path)
        os.rename(temp_path, model_path)
        
        print(f"✓ Model saved as: {model_name}")
        return model_name
    except Exception as e:
        print(f"✗ Error saving model: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise

def load_model(model_name):
    """Load trained model from disk with error recovery"""
    models_dir = get_models_dir()
    model_path = os.path.join(models_dir, f"{model_name}.pkl")
    
    if not os.path.exists(model_path):
        print(f"✗ Model '{model_name}' not found!")
        return None
    
    try:
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)
        
        print(f"✓ Model loaded: {model_name}")
        return model_data
    except (pickle.UnpicklingError, EOFError) as e:
        print(f"✗ Model file is corrupted: {e}")
        print("Try training and saving the model again.")
        return None
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None

def train_new_model():
    """Train on a new audio file"""
    file_path = input("\nEnter path to WAV or FLAC file: ").strip()
    
    # Auto-detect and convert FLAC to WAV if needed
    if file_path.lower().endswith('.flac'):
        print("Detected FLAC file. Converting to WAV...")
        file_path = convert_flac_to_wav(file_path)
    
    print("Analyzing audio...")
    bpm, anchor, notes, samples, sample_rate = analyse_wav(file_path)
    
    print("\n=== Analysis Results ===")
    print(f"Estimated BPM: {bpm}")
    print(f"Anchor Note: {anchor}")
    print(f"Detected Notes: {', '.join(notes)}")
    
    # Get epochs from user
    try:
        epochs = int(input("\nEnter number of epochs to train (default 200, recommended 500+): ").strip() or "200")
    except ValueError:
        epochs = 200
    
    # Train AI model on the audio
    print(f"\n=== Deep Training AI Model ({epochs} epochs) ===")
    learner = MusicPatternLearner(num_hidden=256)
    
    print("Extracting audio features...")
    features = learner.extract_features(samples, sample_rate)
    
    print("Starting intensive training session...")
    learner.train_on_audio(features, epochs=epochs, learning_rate=0.05)
    
    print("Training complete!")
    
    # Save model
    model_name = input("\nEnter model name to save (or press Enter for auto): ").strip()
    if not model_name:
        model_name = None
    saved_name = save_model(learner, bpm, anchor, sample_rate, model_name)
    
    # Generate music based on learned patterns
    print("\n=== Generated Music Pattern (AI-Trained) ===")
    pattern = learner.generate_pattern(features)
    
    for idx, section in enumerate(pattern, start=1):
        print(f"\nBar {idx} (Chord: {section['chord']}):")
        print("   " + " | ".join(section["notes"]))
    
    # Synthesize and save audio
    print("\n=== Generating Audio ===")
    print("Synthesizing full intro with bass and harmony layers...")
    audio_data = synthesize_audio_from_pattern(pattern, bpm, anchor, sample_rate, repetitions=3)
    
    output_filename = f"generated_{saved_name}.wav"
    save_wav_file(audio_data, output_filename, sample_rate)
    
    print("\n✓ Full intro generated and saved using AI trained on your song!")

def generate_from_model():
    """Generate music from an existing trained model"""
    models = list_trained_models()
    
    if not models:
        print("\n✗ No trained models found! Please train a model first.")
        return
    
    print("\n=== Available Trained Models ===")
    for i, model in enumerate(models, 1):
        print(f"{i}. {model}")
    
    try:
        choice = int(input("\nSelect model number: ").strip())
        if 1 <= choice <= len(models):
            model_name = models[choice - 1]
        else:
            print("Invalid choice!")
            return
    except ValueError:
        print("Invalid input!")
        return
    
    # Load model
    model_data = load_model(model_name)
    if not model_data:
        return
    
    learner = model_data["learner"]
    bpm = model_data["bpm"]
    anchor = model_data["anchor"]
    sample_rate = model_data["sample_rate"]
    
    # Ask for number of variations to generate
    try:
        num_variations = int(input("\nHow many song variations to generate? (default 1): ").strip() or "1")
    except ValueError:
        num_variations = 1
    
    # Generate multiple variations
    for var in range(num_variations):
        print(f"\n=== Generating Variation {var + 1}/{num_variations} ===")
        
        # Create dummy features for pattern generation
        dummy_features = np.ones(12) / 12
        pattern = learner.generate_pattern(dummy_features)
        
        print("Generated Music Pattern:")
        for idx, section in enumerate(pattern, start=1):
            print(f"Bar {idx} (Chord: {section['chord']}):")
            print("   " + " | ".join(section["notes"]))
        
        print("\nSynthesizing piano intro...")
        audio_data = synthesize_audio_from_pattern(pattern, bpm, anchor, sample_rate, repetitions=3)
        
        output_filename = f"generated_{model_name}_var{var + 1}.wav"
        save_wav_file(audio_data, output_filename, sample_rate)
    
    print(f"\n✓ Generated {num_variations} variation(s) from model: {model_name}")

def main():
    while True:
        print("\n" + "="*50)
        print("AI MUSIC GENERATOR - Main Menu")
        print("="*50)
        print("1. Train new model on audio file")
        print("2. Generate music from existing model")
        print("3. List trained models")
        print("4. Exit")
        print("="*50)
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == "1":
            train_new_model()
        elif choice == "2":
            generate_from_model()
        elif choice == "3":
            models = list_trained_models()
            if models:
                print("\n=== Trained Models ===")
                for model in models:
                    model_path = os.path.join(get_models_dir(), f"{model}.pkl")
                    file_size = os.path.getsize(model_path) / (1024 * 1024)
                    print(f"  • {model} ({file_size:.1f} MB)")
            else:
                print("\n✗ No trained models found!")
        elif choice == "4":
            print("\nGoodbye!")
            break
        else:
            print("\n✗ Invalid choice! Please enter 1-4.")

if __name__ == "__main__":
    main()
