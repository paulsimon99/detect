#!/usr/bin/env python3
"""Minimal microphone-driven piano note detector."""
from __future__ import annotations

import argparse
import math
import queue
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import DefaultDict, Dict, List, Optional, Tuple, Union

import librosa
import numpy as np

try:
    import sounddevice as sd
except ImportError as exc:  # pragma: no cover - script is unusable without audio I/O
    raise SystemExit(
        "sounddevice is required for detect.py. Install it with 'pip install sounddevice'."
    ) from exc

ScoreNote = Dict[str, Optional[Union[str, int]]]


def flatten_notes(score_notes: List[List[ScoreNote]]) -> List[ScoreNote]:
    """Flatten a nested list of note metadata dicts into a single list."""
    return [note for group in score_notes for note in group]


NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
score_notes: List[List[ScoreNote]] = []
flat_score_notes: List[ScoreNote] = []
played_notes: List[str] = []


def _note_pitch(entry: Union[str, ScoreNote, None]) -> Optional[str]:
    if entry in (None, "-"):
        return None
    if isinstance(entry, dict):
        pitch = entry.get("pitch")
        return str(pitch) if pitch is not None else None
    return entry


def load_score_from_musicxml(path: str) -> Tuple[List[List[ScoreNote]], List[ScoreNote], int]:
    """Read pitch, duration, and type data from a MusicXML score file.
    Returns: (measures, flat_notes, divisions)"""
    try:
        tree = ET.parse(path)
    except FileNotFoundError as exc:
        raise SystemExit(f"Score file '{path}' was not found") from exc
    except ET.ParseError as exc:
        raise SystemExit(f"Failed to parse MusicXML score '{path}': {exc}") from exc

    root = tree.getroot()
    namespace = ""
    if root.tag.startswith("{"):
        namespace = root.tag.split("}", 1)[0] + "}"

    def qname(tag: str) -> str:
        return f"{namespace}{tag}"

    part = root.find(f".//{qname('part')}")
    if part is None:
        raise SystemExit(f"No <part> elements found in score '{path}'")

    divisions = 1  # Default value
    measures: List[List[ScoreNote]] = []
    for measure_elem in part.findall(qname("measure")):
        # Extract divisions from attributes if present
        attrs = measure_elem.find(qname("attributes"))
        if attrs is not None:
            divisions_elem = attrs.find(qname("divisions"))
            if divisions_elem is not None and divisions_elem.text:
                try:
                    divisions = int(divisions_elem.text)
                except ValueError:
                    divisions = 1
        measure_notes: List[ScoreNote] = []
        for note_elem in measure_elem.findall(qname("note")):
            if note_elem.find(qname("rest")) is not None:
                continue

            pitch_elem = note_elem.find(qname("pitch"))
            if pitch_elem is None:
                continue

            step_elem = pitch_elem.find(qname("step"))
            octave_elem = pitch_elem.find(qname("octave"))
            if (
                step_elem is None
                or octave_elem is None
                or step_elem.text is None
                or octave_elem.text is None
            ):
                continue

            alter_elem = pitch_elem.find(qname("alter"))
            accidental = ""
            if alter_elem is not None and alter_elem.text:
                try:
                    alter = int(alter_elem.text)
                except ValueError:
                    alter = 0
                if alter > 0:
                    accidental = "#" * alter
                elif alter < 0:
                    accidental = "b" * (-alter)

            note_pitch = f"{step_elem.text}{accidental}{octave_elem.text}"
            duration_elem = note_elem.find(qname("duration"))
            duration: Optional[int] = None
            if duration_elem is not None and duration_elem.text:
                try:
                    duration = int(duration_elem.text)
                except ValueError:
                    duration = None

            type_elem = note_elem.find(qname("type"))
            note_type = type_elem.text.strip() if (type_elem is not None and type_elem.text) else None

            measure_notes.append(
                {
                    "pitch": note_pitch,
                    "duration": duration,
                    "type": note_type,
                }
            )
        if measure_notes:
            measures.append(measure_notes)

    if not measures:
        raise SystemExit(f"No playable notes found in MusicXML score '{path}'")

    return measures, flatten_notes(measures), divisions

def midi_from_frequency(freq: float) -> Tuple[int, float]:
    """Return the closest MIDI note number and the unrounded semitone value."""
    midi_float = 69 + 12 * math.log2(freq / 440.0)
    midi_int = int(round(midi_float))
    return midi_int, midi_float


def midi_to_note_name(midi: int) -> str:
    octave = (midi // 12) - 1
    name = NOTE_NAMES_SHARP[midi % 12]
    return f"{name}{octave}"


def drain_detection_queue(detection_queue: "queue.Queue[Tuple[float, int, float]]") -> None:
    """Remove any pending detections so stale events do not leak between runs."""

    while True:
        try:
            detection_queue.get_nowait()
        except queue.Empty:
            break

def align_notes(expected, played, match_score=2, mismatch_penalty=-1, gap_penalty=-1):
    """
    Align two note sequences using Needleman-Wunsch.
    - expected: list of ScoreNote dicts (MusicXML notes)
    - played: list of strings (MIDI-detected notes)
    Returns: aligned_expected, aligned_played (lists with '-' for gaps), score
    """
    m, n = len(expected), len(played)
    # Initialize DP matrix
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(1, m + 1):
        dp[i][0] = i * gap_penalty
    for j in range(1, n + 1):
        dp[0][j] = j * gap_penalty
    
    # Fill DP matrix
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            expected_pitch = _note_pitch(expected[i - 1])
            match = dp[i-1][j-1] + (match_score if expected_pitch == played[j-1] else mismatch_penalty)
            delete = dp[i-1][j] + gap_penalty
            insert = dp[i][j-1] + gap_penalty
            dp[i][j] = max(match, delete, insert)
    
    # Backtrace to get alignment
    aligned_exp = []
    aligned_play = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            expected_pitch = _note_pitch(expected[i - 1])
            comparison_score = match_score if expected_pitch == played[j - 1] else mismatch_penalty
        if (
            i > 0
            and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + comparison_score
        ):
            aligned_exp.append(expected[i-1])
            aligned_play.append(played[j-1])
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + gap_penalty:
            aligned_exp.append(expected[i-1])
            aligned_play.append('-')  # Deletion (missed note)
            i -= 1
        else:
            aligned_exp.append('-')  # Insertion (extra/noise)
            aligned_play.append(played[j-1])
            j -= 1
    
    aligned_exp.reverse()
    aligned_play.reverse()
    return aligned_exp, aligned_play, dp[m][n]

def score_alignment(aligned_exp, aligned_play):
    """
    Score the aligned sequences.
    Returns a list of (played_note, status) for each played note.
    """
    scoring = []
    for exp, play in zip(aligned_exp, aligned_play):
        if play == '-':
            continue  # Skip deletions (handle separately as missed expected notes)
        exp_pitch = _note_pitch(exp)
        if exp_pitch is None:
            scoring.append((play, 'noise/extra_wrong'))
        elif exp_pitch == play:
            scoring.append((play, 'correct'))
        else:
            scoring.append((play, 'wrong'))
    return scoring

class LiveNoteDetector:
    """Streams microphone audio and pushes frequency estimates to a queue."""

    def __init__(
        self,
        sample_rate: int,
        block_size: int,
        device: Optional[int],
        min_midi: int,
        max_midi: int,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = device
        self.min_midi = min_midi
        self.max_midi = max_midi
        self.fmin = float(librosa.midi_to_hz(min_midi))
        self.fmax = float(librosa.midi_to_hz(max_midi))
        print(f"* minHz={self.fmin}, maxHz={self.fmax}", flush=True)
        # Frame configuration for librosa.pyin analysis.
        target_power = int(math.ceil(math.log(max(block_size, 1), 2)))
        self.frame_size = max(2048, 1 << target_power)
        print(f"* frame_size={self.frame_size}, target_power={target_power}", flush=True)
        self.hop_length = max(256, self.frame_size // 4) # TODO: with frame_size ≥ 2048, the hop will be frame_size // 4 (≥ 512)
        print(f"* hop_length={self.hop_length}", flush=True) # It’s the number of samples 
        # between successive analysis frames. A smaller hop_length gives more frequent 
        # estimates (higher temporal resolution) but more computation. The formula 
        # balances resolution and efficiency.

        self.results: "queue.Queue[Tuple[float, int, float, float, float]]" = queue.Queue()
        self.stream = sd.InputStream(
            samplerate=sample_rate,
            blocksize=block_size,
            channels=1,
            device=device,
            callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"Audio callback status: {status}", file=sys.stderr, flush=True)
        audio = indata[:, 0]
        level_db = self._estimate_level_db(audio)
        if level_db < -30:
            return
        freq, duration = self._detect_frequency(audio)
        if freq is None or duration is None:
            return
        elif freq < self.fmin or freq > self.fmax:
            return
        timestamp = None
        if hasattr(time_info, "inputBufferAdcTime"): # ADC = Analog-to-Digital Converter, time is in seconds
            timestamp = time_info.inputBufferAdcTime
        elif isinstance(time_info, dict):
            timestamp = time_info.get("input_buffer_adc_time")
        if not isinstance(timestamp, (int, float)):
            timestamp = time.monotonic()
        
        midi_int, midi_float = midi_from_frequency(freq)

        self.results.put((timestamp, midi_int, midi_float, freq, level_db, duration))

    
    def _detect_frequency(self, audio: np.ndarray) -> Tuple[Optional[float], float]:
        if np.max(np.abs(audio)) < 1e-3:
            return None, 0.0
        padded = audio.astype(np.float32, copy=False)
        if len(padded) < self.frame_size:
            padded = np.pad(padded, (0, self.frame_size - len(padded)), mode="constant")
        else:
            padded = padded[: self.frame_size]
        try:
            estimates, voiced_flag, voiced_prob = librosa.pyin(
                padded,
                fmin=self.fmin,
                fmax=self.fmax,
                sr=self.sample_rate,
                frame_length=self.frame_size,
                hop_length=self.hop_length,
                center=False,
            )
        except Exception:
            return None, 0.0
        valid = estimates[~np.isnan(estimates)]
        if valid.size == 0:
            return None, 0.0
        freq = float(np.median(valid))
        duration = len(audio) / self.sample_rate
        if self.fmin <= freq <= self.fmax:
            return freq, duration
        else:
            return None, 0.0

    def _estimate_level_db(self, audio: np.ndarray) -> float:
        """Compute the RMS level in decibels relative to a full-scale 1.0 reference."""
        if len(audio) == 0:
            return -120.0
        frame_length = min(len(audio), self.frame_size)
        if frame_length < 32:
            frame_length = len(audio)
        hop = max(1, frame_length // 2)
        try:
            rms_matrix = librosa.feature.rms(
                y=audio,
                frame_length=frame_length,
                hop_length=hop,
                center=False,
            )
            rms = float(np.mean(rms_matrix))
        except Exception:
            rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms <= 1e-9:
            return -120.0
        return 20.0 * math.log10(rms)

    def start(self) -> None:
        drain_detection_queue(self.results)
        self.stream.start()
        # Wait briefly to allow initial device noise/buffers to be captured and queued
        time.sleep(0.1)
        # Drain any detections captured during device initialization to avoid noise
        drain_detection_queue(self.results)

    def stop(self) -> None:
        self.stream.stop()
        self.stream.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect piano notes from a microphone input.")
    parser.add_argument("--device", type=int, default=None, help="sounddevice input index (optional)")
    parser.add_argument("--sample-rate", type=int, default=22050, help="Sample rate for the audio stream")
    parser.add_argument("--block-size", type=int, default=2048, help="Frames per audio callback")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.5,
        help="Allowed deviation in semitones when matching notes",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=0.5,
        help="Seconds before the same note is reported again",
    )
    parser.add_argument(
        "--min-midi",
        type=int,
        default=21,
        help="Lowest MIDI note to report (default A0)",
    )
    parser.add_argument(
        "--max-midi",
        type=int,
        default=108,
        help="Highest MIDI note to report (default C8)",
    )
    parser.add_argument(
        "--score-file",
        required=True,
        help="Path to the MusicXML (.mxml/.xml) file describing the reference score",
    )
    parser.add_argument(
        "--tempo-bpm",
        type=int,
        default=120,
        help="Tempo in beats per minute (default: 120)",
    )
    parser.add_argument(
        "--lapse-max",
        type=int,
        default=1,
        help="Max lapse in seconds (default: 1)",
    )
    parser.add_argument(
        "--measures",
        type=int,
        default=2,
        help="Number of measures to process (default: 2)",
    )
    return parser.parse_args()

def time_per_note(duration: int, divisions: int, tempo_bpm: int) -> float:
    beats = duration / divisions
    duration_seconds = beats * (60 / tempo_bpm)
    return duration_seconds
    
def flatten_score_notes() -> Tuple[Tuple[int, ScoreNote], ...]:
    ordered: List[Tuple[int, ScoreNote]] = []
    for measure_index, measure in enumerate(score_notes):
        for note in measure:
            ordered.append((measure_index, note))
    if not ordered:
        raise SystemExit("score_notes does not contain any notes")
    return tuple(ordered)


def main() -> None:
    args = parse_args()
    global score_notes, flat_score_notes
    score_notes, flat_score_notes, divisions = load_score_from_musicxml(args.score_file)
    if args.min_midi > args.max_midi:
        raise SystemExit("--min-midi must be <= --max-midi")
    reference_notes = flatten_score_notes()
    reference_index = 0
    detector = LiveNoteDetector(
        args.sample_rate,
        args.block_size,
        args.device,
        args.min_midi,
        args.max_midi,
    )
    detector.start()
    print("idx,score_note,played_note,time_diff,result", flush=True)
    last_announced: DefaultDict[int, float] = defaultdict(float)
    
    try:
        consecutive_wrong_count = 0
        total_wrong = total_correct = 0
        last_midi_time = None
        started = False
        start_time = None
        score_time = 0
        current_measure_index = None
        while True:
            try:
                timestamp, midi_int, midi_float, freq, level_db, duration = detector.results.get(timeout=0.1)
            except queue.Empty:
                continue
            if midi_int < args.min_midi or midi_int > args.max_midi:
                continue
            if abs(midi_float - midi_int) > args.tolerance: 
                # Filter detections that are too far from a valid MIDI value
                continue
            if level_db < -28.0:
                continue

            expected_measure_index, expected_note = reference_notes[reference_index]
            if expected_measure_index >= args.measures:
                break

            # Calculate duration in seconds for the expected note
            score_dur_secs = 0.0
            if expected_note.get("duration") is not None:
                score_dur_secs = time_per_note(
                    expected_note["duration"], 
                    divisions, 
                    args.tempo_bpm
                )
            else:
                print(f"!!! No score_dur_secs for note {expected_note['pitch']}", flush=True)

            last_time = last_announced[midi_int]
            if timestamp - last_time < args.cooldown:
                # print(f" ! Skip Cooldown: {timestamp - last_time:.2f} seconds, threshold: {args.cooldown:.2f} seconds", flush=True)
                continue
            # print(f" OK Cooldown: {timestamp - last_time:.2f} seconds, threshold: {args.cooldown:.2f} seconds", flush=True)
            
            last_announced[midi_int] = timestamp
            note_name = midi_to_note_name(midi_int)
            played_notes.append(note_name)
            realtime = time.monotonic()
            if last_midi_time is not None:
                time_diff = realtime - last_midi_time
            else:
                time_diff = 0
            last_midi_time = realtime

            if not started:
                started = True
                start_time = realtime # TODO: Use realtime or timestamp from the midi note?
                score_time = score_dur_secs
                print(
                    f"***** STARTED: Tutor started after detecting {note_name}, expecting {expected_note['pitch']}",
                    flush=True,
                )
            
            if current_measure_index != expected_measure_index:
                current_measure_index = expected_measure_index
            
            matches_expected = (note_name == expected_note['pitch'])

            if reference_index == 1:
                elapsed_time = score_dur_secs
            else:
                elapsed_time = realtime - start_time

            if reference_index > 1:
                score_time += score_dur_secs

            # Adjust start_time to sync elapsed time to score_time
            lapse_time = elapsed_time - score_time
            start_time += lapse_time

            if matches_expected:
                reference_index += 1
                consecutive_wrong_count = 0
            else: # wrong note played
                consecutive_wrong_count += 1
                if consecutive_wrong_count <= 2:
                    print(
                    f"{reference_index},{expected_note['pitch']},{note_name},{time_diff:.2f},wrong:{consecutive_wrong_count}",
                    flush=True,
                    )
                    continue

            if matches_expected and abs(lapse_time) < args.lapse_max:
                result = "correct"
                total_correct += 1
            else:
                result = "wrong" # Mark the previous measure as wrong since the error propagates to the next measure
                total_wrong += 1
                reference_index += 1
                consecutive_wrong_count = 0

            print(
                f"{reference_index-1}:{expected_note['pitch']},{note_name},{time_diff:.2f},{result}***",
                flush=True,
            )

            print(f" score_secs={score_dur_secs},midi_duration={duration:.2f},score_time={score_time:.2f},elapsed_time={elapsed_time:.2f},lapse_time={lapse_time:.2f}", flush=True)

            if reference_index >= len(reference_notes):
                break

    except KeyboardInterrupt:
        print("\nStopping detector...")
    finally:
        detector.stop()

    print("* Score ----------------")
    print(f"Total correct: {total_correct}, total wrong: {total_wrong}, among {len(reference_notes)} notes in score", flush=True)
    print(f"Accuracy: {100.0 * total_correct / len(reference_notes):.2f}%", flush=True)

if __name__ == "__main__":
    main()
