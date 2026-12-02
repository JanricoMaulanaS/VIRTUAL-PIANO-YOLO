/* ==========================================================================
   GESTURE SYNTH — Web Audio Engine, Visualizer, SSE Client & Song Mode
   ========================================================================== */

(() => {
  // --------------------------------------------------------------------------
  // 1. MUSICAL CONSTANTS (EXACT GESTURE SYNTH MAPPING)
  // --------------------------------------------------------------------------
  const CHROMATIC = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"];
  const KEY_BASE_FREQ = {
    A: 220.0,
    "A#": 233.08,
    B: 246.94,
    C: 261.63,
    "C#": 277.18,
    D: 293.66,
    "D#": 311.13,
    E: 329.63,
    F: 349.23,
    "F#": 369.99,
    G: 392.0,
    "G#": 415.3,
  };
  const MAJOR_INTERVALS = [0, 2, 4, 5, 7, 9, 11];
  const ROMAN_MAJOR = ["", "I", "II", "III", "IV", "V", "VI", "VII"];
  const ROMAN_MINOR = ["", "i", "ii", "iii", "iv", "v", "vi", "vii"];
  const DEGREE_COLORS = {
    1: [232, 161, 61],
    2: [210, 50, 120],
    3: [180, 40, 150],
    4: [240, 210, 40],
    5: [245, 120, 30],
    6: [230, 40, 40],
    7: [100, 200, 250],
  };

  const LEFT_EMOJIS = { 1: "☝️", 2: "✌️", 3: "🤟", 4: "🖖", 5: "🖐️", 6: "🤘", 7: "🤟" };
  const RIGHT_EMOJIS = { 1: "☝️", 2: "✌️", 3: "🤟", 4: "🖖" };

  // Guided Songs catalogue
  const SONGS = {
    twinkle: {
      title: "Twinkle, Twinkle, Little Star",
      key: "A",
      bpm: 120,
      lines: [
        [
          { deg: 1, major: true, qual: 1, beats: 4, lyric: "Twinkle, twinkle," },
          { deg: 4, major: true, qual: 1, beats: 2, lyric: "little" },
          { deg: 1, major: true, qual: 1, beats: 2, lyric: "star," },
        ],
        [
          { deg: 4, major: true, qual: 1, beats: 2, lyric: "How I" },
          { deg: 1, major: true, qual: 1, beats: 2, lyric: "wonder" },
          { deg: 5, major: true, qual: 4, beats: 2, lyric: "what you" },
          { deg: 1, major: true, qual: 1, beats: 2, lyric: "are!" },
        ],
        [
          { deg: 1, major: true, qual: 1, beats: 2, lyric: "Up above the" },
          { deg: 4, major: true, qual: 1, beats: 2, lyric: "world so" },
          { deg: 1, major: true, qual: 1, beats: 2, lyric: "high," },
          { deg: 5, major: true, qual: 4, beats: 2, lyric: "Like a diamond" },
        ],
        [
          { deg: 1, major: true, qual: 1, beats: 4, lyric: "in the" },
          { deg: 5, major: true, qual: 1, beats: 2, lyric: "sky" },
          { deg: 1, major: true, qual: 1, beats: 2, lyric: "✨" },
        ],
      ],
    },
    amazing: {
      title: "Amazing Grace",
      key: "G",
      bpm: 96,
      lines: [
        [
          { deg: 1, major: true, qual: 1, beats: 4, lyric: "Amazing grace," },
          { deg: 4, major: true, qual: 1, beats: 3, lyric: "how sweet" },
          { deg: 1, major: true, qual: 1, beats: 3, lyric: "the sound," },
        ],
        [
          { deg: 1, major: true, qual: 1, beats: 4, lyric: "That saved a" },
          { deg: 6, major: false, qual: 1, beats: 2, lyric: "wretch" },
          { deg: 5, major: true, qual: 4, beats: 4, lyric: "like me." },
        ],
        [
          { deg: 1, major: true, qual: 1, beats: 3, lyric: "I once was" },
          { deg: 4, major: true, qual: 1, beats: 3, lyric: "lost, but" },
          { deg: 1, major: true, qual: 1, beats: 3, lyric: "now am found," },
        ],
        [
          { deg: 6, major: false, qual: 1, beats: 3, lyric: "Was blind, but" },
          { deg: 5, major: true, qual: 4, beats: 3, lyric: "now I" },
          { deg: 1, major: true, qual: 1, beats: 4, lyric: "see." },
        ],
      ],
    },
  };

  // 5-Step Interactive Quick Tutorial
  const TUTORIAL_STEPS = [
    { oneHanded: true, key: "A", deg: 1, major: true, qual: 1, title: "Play A major", hint: "Tangan Kiri: 1 jari, miring ke dalam (Major ↗️)" },
    { oneHanded: true, key: "A", deg: 4, major: true, qual: 1, title: "Play D major", hint: "Tangan Kiri: 4 jari, miring ke dalam (Major ↗️)" },
    { oneHanded: true, key: "A", deg: 4, major: false, qual: 1, title: "Play D minor", hint: "Tangan Kiri: 4 jari, miring ke luar (Minor ↖️)" },
    { oneHanded: false, key: "A", deg: 1, major: true, qual: 1, title: "Play A major (2 Hands)", hint: "Kiri: 1 jari (Major) + Kanan: 1 jari (Root)" },
    { oneHanded: false, key: "A", deg: 1, major: true, qual: 4, title: "Play A dom7", hint: "Kiri: 1 jari (Major) + Kanan: 4 jari (Dom 7)" },
  ];

  // --------------------------------------------------------------------------
  // 2. APPLICATION STATE
  // --------------------------------------------------------------------------
  const state = {
    started: false,
    key: "A",
    tone: "triangle",
    oneHanded: false,
    pitchLowerEnabled: false,
    pitchRaiseEnabled: false,
    guideVisible: true,
    yoloEnabled: true,

    // Live telemetry from Python YOLO + MediaPipe
    telemetry: {
      left_detected: false,
      right_detected: false,
      left_degree: 0,
      left_is_major: true,
      left_pitch_zone: "off",
      right_quality: 0,
      right_thumb_low: true,
      right_volume: 0.65,
      right_filter_tilt: 0.0,
      landmarks: [],
      fps: 0,
    },

    // Active chord state
    activeChordSig: "",
    activeDegree: 0,
    activeIsMajor: true,
    activeQuality: 0,

    // Quick Tutorial state
    tutorialActive: false,
    tutorialStepIdx: 0,
    tutorialMatchStart: 0,

    // Guided Song state
    songModeActive: false,
    currentSongKey: "twinkle",
    songFlatSteps: [],
    songStepIdx: 0,
    songPlaying: false,
    songMyPace: true,
    songBpm: 120,
    songLastBeatTime: 0,
    songMatchStart: 0,
  };

  // --------------------------------------------------------------------------
  // 3. WEB AUDIO SYNTH ENGINE
  // --------------------------------------------------------------------------
  class GestureSynthAudio {
    constructor() {
      this.ctx = null;
      this.masterGain = null;
      this.filter = null;
      this.reverbNode = null;
      this.reverbWet = null;
      this.dreamyWave = null;
      this.activeVoices = [];
      this.currentTone = "triangle";
    }

    init() {
      if (this.ctx) {
        if (this.ctx.state === "suspended") this.ctx.resume();
        return;
      }
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();

      this.filter = this.ctx.createBiquadFilter();
      this.filter.type = "lowpass";
      this.filter.frequency.value = 1200;
      this.filter.Q.value = 0.7;

      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.85;

      // DynamicsCompressor agar suara lantang, tebal, dan tidak pecah/clipping
      this.compressor = this.ctx.createDynamicsCompressor();
      this.compressor.threshold.value = -12;
      this.compressor.knee.value = 18;
      this.compressor.ratio.value = 6;
      this.compressor.attack.value = 0.005;
      this.compressor.release.value = 0.15;

      // Reverb convolver untuk preset Dreamy ✨ (2.6s stereo decay)
      this.reverbNode = this.ctx.createConvolver();
      this.reverbNode.buffer = this._createReverbImpulse(2.6, 2.4);
      this.reverbWet = this.ctx.createGain();
      this.reverbWet.gain.value = 0.0;

      this.filter.connect(this.masterGain);
      this.filter.connect(this.reverbNode);
      this.reverbNode.connect(this.reverbWet);
      this.reverbWet.connect(this.masterGain);
      this.masterGain.connect(this.compressor);
      this.compressor.connect(this.ctx.destination);

      // PeriodicWave untuk Dreamy ✨
      const real = new Float32Array([0, 1.0, 0.24, 0.11, 0.045, 0.018]);
      const imag = new Float32Array(real.length);
      this.dreamyWave = this.ctx.createPeriodicWave(real, imag);
    }

    _createReverbImpulse(duration, decay) {
      const rate = this.ctx.sampleRate;
      const len = Math.floor(rate * duration);
      const buf = this.ctx.createBuffer(2, len, rate);
      for (let ch = 0; ch < 2; ch++) {
        const data = buf.getChannelData(ch);
        for (let i = 0; i < len; i++) {
          data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, decay);
        }
      }
      return buf;
    }

    setTone(tone) {
      this.currentTone = tone;
      if (this.reverbWet && this.ctx) {
        const wet = tone === "dreamy" ? 0.32 : tone === "piano" ? 0.12 : 0.0;
        this.reverbWet.gain.setTargetAtTime(wet, this.ctx.currentTime, 0.08);
      }
    }

    setVolume(vol01) {
      if (!this.masterGain || !this.ctx) return;
      const toneScale =
        this.currentTone === "sawtooth" ? 0.95 :
        this.currentTone === "square" ? 0.78 :
        this.currentTone === "dreamy" ? 1.25 :
        this.currentTone === "piano" ? 1.45 : 1.35;
      // Floor 0.30 agar suara tetap jelas terdengar meski tangan kanan di posisi agak bawah
      const shaped = 0.30 + Math.max(0.0, Math.min(1.0, vol01)) * 0.70;
      const target = shaped * toneScale;
      this.masterGain.gain.setTargetAtTime(target, this.ctx.currentTime, 0.04);
    }

    setFilterTilt(tilt) {
      if (!this.filter || !this.ctx) return;
      const now = this.ctx.currentTime;
      let freq = 1200;
      let q = 0.7;
      if (tilt < 0) {
        freq = 1200 - Math.abs(tilt) * 950;
        q = 0.7 + Math.abs(tilt) * 1.5;
      } else {
        freq = 1200 + tilt * 3800;
        q = 0.7 + tilt * 4.5;
      }
      if (this.currentTone === "dreamy") q = Math.min(q, 1.35);
      this.filter.frequency.setTargetAtTime(Math.max(200, freq), now, 0.05);
      this.filter.Q.setTargetAtTime(q, now, 0.05);
    }

    playChord(freqs) {
      if (!this.ctx) this.init();
      const now = this.ctx.currentTime;
      this.stopAll(0.10);

      if (!freqs || freqs.length === 0) return;

      const perNoteGain = 1.0 / Math.max(1.8, freqs.length * 0.55);
      freqs.forEach((f) => {
        if (this.currentTone === "dreamy") {
          [-1.5, 0, 1.5].forEach((detuneCents) => {
            const osc = this.ctx.createOscillator();
            const g = this.ctx.createGain();
            osc.setPeriodicWave(this.dreamyWave);
            osc.frequency.setValueAtTime(f, now);
            osc.detune.setValueAtTime(detuneCents, now);
            g.gain.setValueAtTime(0.0001, now);
            g.gain.linearRampToValueAtTime(perNoteGain * 0.42, now + 0.18);
            osc.connect(g);
            g.connect(this.filter);
            osc.start(now);
            this.activeVoices.push({ osc, g });
          });
        } else if (this.currentTone === "piano") {
          // Multi-harmonic acoustic piano feel
          [
            [1, 1.0, 2.2],
            [2, 0.38, 1.4],
            [3, 0.14, 0.9],
          ].forEach(([mult, amp, decay]) => {
            const osc = this.ctx.createOscillator();
            const g = this.ctx.createGain();
            osc.type = mult === 1 ? "triangle" : "sine";
            osc.frequency.setValueAtTime(f * mult, now);
            g.gain.setValueAtTime(0.0001, now);
            g.gain.linearRampToValueAtTime(perNoteGain * amp, now + 0.012);
            g.gain.exponentialRampToValueAtTime(0.001, now + decay);
            osc.connect(g);
            g.connect(this.filter);
            osc.start(now);
            this.activeVoices.push({ osc, g });
          });
        } else {
          const osc = this.ctx.createOscillator();
          const g = this.ctx.createGain();
          osc.type = this.currentTone;
          osc.frequency.setValueAtTime(f, now);
          g.gain.setValueAtTime(0.0001, now);
          g.gain.linearRampToValueAtTime(perNoteGain, now + 0.04);
          osc.connect(g);
          g.connect(this.filter);
          osc.start(now);
          this.activeVoices.push({ osc, g });
        }
      });
    }

    stopAll(releaseSec = 0.14) {
      if (!this.ctx) return;
      const now = this.ctx.currentTime;
      this.activeVoices.forEach(({ osc, g }) => {
        try {
          g.gain.cancelScheduledValues(now);
          g.gain.setTargetAtTime(0.0001, now, releaseSec / 3);
          osc.stop(now + releaseSec + 0.05);
        } catch (_) {}
      });
      this.activeVoices = [];
    }
  }

  const audio = new GestureSynthAudio();

  // --------------------------------------------------------------------------
  // 4. CHORD CALCULATION ENGINE
  // --------------------------------------------------------------------------
  function semitoneFreq(baseFreq, semitones) {
    return baseFreq * Math.pow(2, semitones / 12);
  }

  function getNoteNameForDegree(key, degree, semitoneOffset = 0) {
    const keyIdx = CHROMATIC.indexOf(key);
    const semi = (keyIdx + MAJOR_INTERVALS[degree - 1] + semitoneOffset + 120) % 12;
    return CHROMATIC[semi];
  }

  function buildChord(key, degree, isMajor, quality, thumbLow, semitoneOffset = 0) {
    const baseFreq = KEY_BASE_FREQ[key] || 220.0;
    const rootSemi = MAJOR_INTERVALS[degree - 1] + semitoneOffset;
    const rootFreq = semitoneFreq(baseFreq, rootSemi);

    const thirdSemi = isMajor ? 4 : 3;
    const fifthSemi = 7;
    const dim5Semi = 6;
    const maj7Semi = 11;
    const dom7Semi = 10;
    const dim7Semi = 9;

    let intervals;
    let suffix = isMajor ? "" : "m";
    let roman = isMajor ? ROMAN_MAJOR[degree] : ROMAN_MINOR[degree];

    if (quality === 1) {
      intervals = [0, fifthSemi, 12, 12 + thirdSemi];
    } else if (quality === 2) {
      intervals = [thirdSemi, fifthSemi, 12, 12 + thirdSemi];
      suffix += "⁶";
      roman += "⁶";
    } else if (quality === 3) {
      intervals = [0, thirdSemi, fifthSemi, isMajor ? maj7Semi : dom7Semi];
      suffix = isMajor ? "maj7" : "m7";
      roman += isMajor ? "maj7" : "7";
    } else {
      if (isMajor) {
        intervals = [0, thirdSemi, fifthSemi, dom7Semi];
        suffix = "7";
        roman += "7";
      } else {
        intervals = [0, thirdSemi, dim5Semi, dim7Semi];
        suffix = "°7";
        roman += "°7";
      }
    }

    const freqs = intervals.map((semi) => {
      const f = semitoneFreq(rootFreq, semi);
      return thumbLow ? f / 2 : f;
    });

    const noteName = getNoteNameForDegree(key, degree, semitoneOffset);
    const shiftPrefix = semitoneOffset > 0 ? "♯" : semitoneOffset < 0 ? "♭" : "";

    return {
      freqs,
      chordName: `${noteName}${suffix}`,
      romanLabel: `${shiftPrefix}${roman}`,
    };
  }

  // --------------------------------------------------------------------------
  // 5. DOM REFERENCES & GUIDE RENDERING
  // --------------------------------------------------------------------------
  const el = {
    videoFeed: document.getElementById("videoFeed"),
    canvas: document.getElementById("overlayCanvas"),
    startOverlay: document.getElementById("startOverlay"),
    btnPlayNow: document.getElementById("btnPlayNow"),
    btnStartTutorial: document.getElementById("btnStartTutorial"),
    btnStartSongs: document.getElementById("btnStartSongs"),
    keySelect: document.getElementById("keySelect"),
    toneSelect: document.getElementById("toneSelect"),
    guideToggle: document.getElementById("guideToggle"),
    yoloToggleBtn: document.getElementById("yoloToggleBtn"),
    fpsBadge: document.getElementById("fpsBadge"),
    leftGuidePanel: document.getElementById("leftGuidePanel"),
    rightGuidePanel: document.getElementById("rightGuidePanel"),
    leftGuideRows: document.getElementById("leftGuideRows"),
    tiltMinorChip: document.getElementById("tiltMinorChip"),
    tiltMajorChip: document.getElementById("tiltMajorChip"),
    qualLabel3: document.getElementById("qualLabel3"),
    qualLabel4: document.getElementById("qualLabel4"),
    octaveLowChip: document.getElementById("octaveLowChip"),
    octaveHighChip: document.getElementById("octaveHighChip"),
    volBars: Array.from(document.querySelectorAll("#volumeBars .vol-bar")),
    chordDisplay: document.getElementById("chordDisplay"),
    qualityDisplay: document.getElementById("qualityDisplay"),
    helpButton: document.getElementById("helpButton"),
    helpModal: document.getElementById("helpModal"),
    closeHelp: document.getElementById("closeHelp"),
    modeSegmented: document.getElementById("modeSegmented"),
    btnPitchLower: document.getElementById("btnPitchLower"),
    btnPitchRaise: document.getElementById("btnPitchRaise"),
    btnHelpYolo: document.getElementById("btnHelpYolo"),
    btnHelpGuidedSongs: document.getElementById("btnHelpGuidedSongs"),
    tutorialOverlay: document.getElementById("tutorialOverlay"),
    tutorialCard: document.getElementById("tutorialCard"),
    tutorialStepLabel: document.getElementById("tutorialStepLabel"),
    tutorialPrompt: document.getElementById("tutorialPrompt"),
    tutorialHint: document.getElementById("tutorialHint"),
    tutorialProgressFill: document.getElementById("tutorialProgressFill"),
    btnSkipTutorial: document.getElementById("btnSkipTutorial"),
    songTutorialToggleButton: document.getElementById("songTutorialToggleButton"),
    guidedSongsOverlay: document.getElementById("guidedSongsOverlay"),
    btnBackToSynth: document.getElementById("btnBackToSynth"),
    songTutorialView: document.getElementById("songTutorialView"),
    tutorialPhraseLayer: document.getElementById("tutorialPhraseLayer"),
    cueLeftBox: document.getElementById("cueLeftBox"),
    cueRightBox: document.getElementById("cueRightBox"),
    cueChordName: document.getElementById("cueChordName"),
    cueQualityName: document.getElementById("cueQualityName"),
    tutorialModeToggle: document.getElementById("tutorialModeToggle"),
    tutorialPlayPauseButton: document.getElementById("tutorialPlayPauseButton"),
    tutorialTempoInput: document.getElementById("tutorialTempoInput"),
    transportSongTitle: document.getElementById("transportSongTitle"),
  };

  function rebuildLeftGuide() {
    el.leftGuideRows.innerHTML = "";
    for (let deg = 7; deg >= 1; deg--) {
      const note = getNoteNameForDegree(state.key, deg, 0);
      const row = document.createElement("div");
      row.className = "guide-row";
      row.dataset.deg = String(deg);
      row.innerHTML = `<span class="note-label">${note}</span><span class="hand-emoji">${LEFT_EMOJIS[deg]}</span>`;
      el.leftGuideRows.appendChild(row);
    }
  }

  function updateGuideHighlights(deg, isMajor, qual, thumbLow, volume) {
    // Left degrees
    el.leftGuideRows.querySelectorAll(".guide-row").forEach((r) => {
      r.classList.toggle("active", Number(r.dataset.deg) === deg);
    });
    el.tiltMajorChip.classList.toggle("active", isMajor);
    el.tiltMinorChip.classList.toggle("active", !isMajor);

    // Right quality labels switch dynamically for Major vs Minor
    el.qualLabel3.textContent = isMajor ? "Maj 7" : "Min 7";
    el.qualLabel4.textContent = isMajor ? "Dom 7" : "Dim 7";

    document.querySelectorAll("#rightGuideRows .guide-row").forEach((r) => {
      r.classList.toggle("active", Number(r.dataset.qual) === qual);
    });
    el.octaveLowChip.classList.toggle("active", thumbLow);
    el.octaveHighChip.classList.toggle("active", !thumbLow);

    // 8-bar Volume Meter
    const litCount = Math.round(Math.max(0, Math.min(1, volume)) * el.volBars.length);
    el.volBars.forEach((bar, idx) => {
      bar.classList.toggle("lit", idx < litCount);
    });
  }

  // --------------------------------------------------------------------------
  // 6. MAIN TELEMETRY PROCESSOR (HANDS -> SYNTH + TUTORIAL + SONGS)
  // --------------------------------------------------------------------------
  function processTelemetry(tel) {
    state.telemetry = tel;
    el.fpsBadge.textContent = `${Math.round(tel.fps || 0)} FPS`;

    if (!state.started) return;

    const deg = tel.left_degree || 0;
    const isMajor = Boolean(tel.left_is_major);

    let qual = tel.right_quality || 0;
    let thumbLow = Boolean(tel.right_thumb_low);
    let volume = tel.right_volume ?? 0.65;
    let filterTilt = tel.right_filter_tilt ?? 0.0;

    if (state.oneHanded) {
      qual = deg > 0 ? 1 : 0;
      thumbLow = true;
      volume = 0.65;
      filterTilt = 0.0;
    }

    // Pitch shift from left-hand vertical zone
    let semitoneOffset = 0;
    if (state.pitchRaiseEnabled && tel.left_pitch_zone === "raise") semitoneOffset = 1;
    if (state.pitchLowerEnabled && tel.left_pitch_zone === "lower") semitoneOffset = -1;

    updateGuideHighlights(deg, isMajor, qual, thumbLow, volume);

    // Auto-play song mutes live hand synth
    const muteLiveHands = state.songModeActive && !state.songMyPace && state.songPlaying;

    if (deg > 0 && qual > 0 && !muteLiveHands) {
      const chord = buildChord(state.key, deg, isMajor, qual, thumbLow, semitoneOffset);
      const sig = `${state.key}|${state.tone}|${deg}|${isMajor}|${qual}|${thumbLow}|${semitoneOffset}`;
      if (sig !== state.activeChordSig) {
        state.activeChordSig = sig;
        audio.playChord(chord.freqs);
      }
      audio.setVolume(volume);
      audio.setFilterTilt(filterTilt);

      state.activeDegree = deg;
      state.activeIsMajor = isMajor;
      state.activeQuality = qual;
      el.chordDisplay.textContent = chord.chordName;
      el.qualityDisplay.textContent = chord.romanLabel;
    } else if (!muteLiveHands) {
      if (state.activeChordSig !== "") {
        state.activeChordSig = "";
        audio.stopAll(0.14);
      }
      state.activeDegree = 0;
      state.activeQuality = 0;
      el.chordDisplay.textContent = "--";
      el.qualityDisplay.innerHTML = "&nbsp;";
    }

    // Check Interactive Tutorial progress
    if (state.tutorialActive) {
      evaluateTutorialStep(deg, isMajor, qual);
    }

    // Check Guided Song progress (My Pace mode)
    if (state.songModeActive) {
      evaluateSongStep(deg, isMajor, qual);
    }
  }

  // --------------------------------------------------------------------------
  // 7. QUICK TUTORIAL (5 INTERACTIVE STEPS)
  // --------------------------------------------------------------------------
  function startQuickTutorial() {
    state.tutorialActive = true;
    state.tutorialStepIdx = 0;
    state.tutorialMatchStart = 0;
    el.tutorialOverlay.classList.remove("hidden");
    loadTutorialStep();
  }

  function loadTutorialStep() {
    const step = TUTORIAL_STEPS[state.tutorialStepIdx];
    if (!step) {
      finishQuickTutorial();
      return;
    }
    setPlayingMode(step.oneHanded);
    state.key = step.key;
    el.keySelect.value = step.key;
    rebuildLeftGuide();

    el.tutorialStepLabel.textContent = `TUTORIAL · STEP ${state.tutorialStepIdx + 1} / ${TUTORIAL_STEPS.length}`;
    el.tutorialPrompt.textContent = step.title;
    el.tutorialHint.textContent = step.hint;
    el.tutorialProgressFill.style.width = "0%";
    el.tutorialCard.classList.remove("matched");
    state.tutorialMatchStart = 0;
  }

  function evaluateTutorialStep(deg, isMajor, qual) {
    const step = TUTORIAL_STEPS[state.tutorialStepIdx];
    if (!step) return;
    const isMatch = deg === step.deg && isMajor === step.major && qual === step.qual;
    const now = performance.now();

    if (isMatch) {
      if (state.tutorialMatchStart === 0) state.tutorialMatchStart = now;
      const pct = Math.min(100, ((now - state.tutorialMatchStart) / 1400) * 100);
      el.tutorialProgressFill.style.width = `${pct}%`;
      el.tutorialCard.classList.add("matched");
      if (pct >= 100) {
        state.tutorialStepIdx += 1;
        loadTutorialStep();
      }
    } else {
      state.tutorialMatchStart = 0;
      el.tutorialProgressFill.style.width = "0%";
      el.tutorialCard.classList.remove("matched");
    }
  }

  function finishQuickTutorial() {
    state.tutorialActive = false;
    el.tutorialOverlay.classList.add("hidden");
    setPlayingMode(false);
  }

  // --------------------------------------------------------------------------
  // 8. GUIDED SONGS MODE (MY PACE & AUTO-PLAY)
  // --------------------------------------------------------------------------
  function openSongTutorial(songKey) {
    const song = SONGS[songKey];
    if (!song) return;

    state.currentSongKey = songKey;
    state.songModeActive = true;
    state.songStepIdx = 0;
    state.songPlaying = true;
    state.songBpm = song.bpm;
    state.songLastBeatTime = performance.now();
    state.songMatchStart = 0;

    state.key = song.key;
    el.keySelect.value = song.key;
    rebuildLeftGuide();

    el.tutorialTempoInput.value = String(song.bpm);
    el.transportSongTitle.textContent = song.title;
    el.tutorialPlayPauseButton.textContent = "❚❚";
    el.songTutorialToggleButton.textContent = "Back to Main";

    // Flatten song phrases
    state.songFlatSteps = [];
    el.tutorialPhraseLayer.innerHTML = "";

    song.lines.forEach((line) => {
      const lineDiv = document.createElement("div");
      lineDiv.className = "phrase-line";
      line.forEach((item) => {
        const idx = state.songFlatSteps.length;
        const chordInfo = buildChord(song.key, item.deg, item.major, item.qual, true, 0);
        state.songFlatSteps.push({ ...item, chordName: chordInfo.chordName });

        const itemDiv = document.createElement("div");
        itemDiv.className = "phrase-item";
        itemDiv.dataset.idx = String(idx);
        itemDiv.innerHTML = `<div class="phrase-chord">${chordInfo.chordName}</div><div class="phrase-lyric">${item.lyric}</div>`;
        itemDiv.addEventListener("click", () => {
          state.songStepIdx = idx;
          state.songLastBeatTime = performance.now();
          renderSongCue();
        });
        lineDiv.appendChild(itemDiv);
      });
      el.tutorialPhraseLayer.appendChild(lineDiv);
    });

    el.guidedSongsOverlay.classList.add("hidden");
    el.songTutorialView.classList.remove("hidden");
    renderSongCue();
  }

  function closeSongTutorial() {
    state.songModeActive = false;
    state.songPlaying = false;
    audio.stopAll(0.12);
    el.songTutorialView.classList.add("hidden");
    el.songTutorialToggleButton.textContent = "✨ Guided Songs ✨";
  }

  function renderSongCue() {
    const step = state.songFlatSteps[state.songStepIdx];
    if (!step) return;
    const qualNames = { 1: "Root", 2: "1st", 3: step.major ? "Maj 7" : "Min 7", 4: step.major ? "Dom 7" : "Dim 7" };
    el.cueLeftBox.textContent = LEFT_EMOJIS[step.deg] || "☝️";
    el.cueRightBox.textContent = RIGHT_EMOJIS[step.qual] || "☝️";
    el.cueChordName.textContent = step.chordName;
    el.cueQualityName.textContent = qualNames[step.qual] || "Root";

    el.tutorialPhraseLayer.querySelectorAll(".phrase-item").forEach((node) => {
      const active = Number(node.dataset.idx) === state.songStepIdx;
      node.classList.toggle("active", active);
      if (active) node.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });

    // Jika mode Auto-play, langsung bunyikan chord target
    if (!state.songMyPace && state.songPlaying) {
      const chord = buildChord(state.key, step.deg, step.major, step.qual, true, 0);
      audio.setVolume(0.65);
      audio.setFilterTilt(0);
      audio.playChord(chord.freqs);
    }
  }

  function evaluateSongStep(deg, isMajor, qual) {
    const step = state.songFlatSteps[state.songStepIdx];
    if (!step) return;

    const leftOk = deg === step.deg && isMajor === step.major;
    const rightOk = state.oneHanded ? leftOk : qual === step.qual;

    el.cueLeftBox.classList.toggle("ok", leftOk);
    el.cueLeftBox.classList.toggle("wrong", !leftOk && deg > 0);
    el.cueRightBox.classList.toggle("ok", rightOk);
    el.cueRightBox.classList.toggle("wrong", !rightOk && qual > 0);

    if (!state.songPlaying) return;

    const now = performance.now();
    if (state.songMyPace) {
      if (leftOk && rightOk) {
        if (state.songMatchStart === 0) state.songMatchStart = now;
        if (now - state.songMatchStart >= 650) {
          state.songMatchStart = 0;
          state.songStepIdx = (state.songStepIdx + 1) % state.songFlatSteps.length;
          renderSongCue();
        }
      } else {
        state.songMatchStart = 0;
      }
    }
  }

  // --------------------------------------------------------------------------
  // 9. CANVAS VISUALIZER (LANDMARKS + SYMMETRICAL DUAL SINE WAVES)
  // --------------------------------------------------------------------------
  const ctx2d = el.canvas.getContext("2d");

  function resizeCanvas() {
    el.canvas.width = window.innerWidth;
    el.canvas.height = window.innerHeight;
  }
  window.addEventListener("resize", resizeCanvas);
  resizeCanvas();

  function renderFrame(timestamp) {
    const w = el.canvas.width;
    const h = el.canvas.height;
    ctx2d.clearRect(0, 0, w, h);

    // Auto-play song timer
    if (state.songModeActive && state.songPlaying && !state.songMyPace) {
      const step = state.songFlatSteps[state.songStepIdx];
      if (step) {
        const msPerBeat = 60000 / Math.max(40, state.songBpm);
        if (timestamp - state.songLastBeatTime >= step.beats * msPerBeat) {
          state.songLastBeatTime = timestamp;
          state.songStepIdx = (state.songStepIdx + 1) % state.songFlatSteps.length;
          renderSongCue();
        }
      }
    }

    // 1. Gambar 21 titik landmark putih semi-transparan (#ffffff80, radius 4px)
    const landmarksList = state.telemetry.landmarks || [];
    ctx2d.fillStyle = "rgba(255, 255, 255, 0.55)";
    for (const handPts of landmarksList) {
      for (const [nx, ny] of handPts) {
        ctx2d.beginPath();
        ctx2d.arc(nx * w, ny * h, 4, 0, Math.PI * 2);
        ctx2d.fill();
      }
    }

    // 2. Gambar Symmetrical Dual Sine-Wave Visualizer di kiri & kanan #chordDisplay
    if (state.activeDegree > 0 && state.activeQuality > 0) {
      const rgb = DEGREE_COLORS[state.activeDegree] || [232, 161, 61];
      const alphaBase = state.activeIsMajor ? 0.95 : 0.65;
      const vol = state.oneHanded ? 0.65 : (state.telemetry.right_volume ?? 0.65);
      const tilt = state.oneHanded ? 0.0 : (state.telemetry.right_filter_tilt ?? 0.0);

      const centerX = w * 0.5;
      const centerY = h - 76;
      const gap = 82;
      const span = Math.min(340, w * 0.32);
      const layers = Math.min(state.activeQuality, 3);
      const t = timestamp * 0.004;

      for (let layer = 0; layer < layers; layer++) {
        const layerAmp = (10 + vol * 32) * (1 - layer * 0.22);
        const freq = 0.032 + (tilt + 1) * 0.018 + layer * 0.012;
        const speed = t * (1.2 + layer * 0.45);

        [-1, 1].forEach((dir) => {
          ctx2d.beginPath();
          const steps = 36;
          for (let i = 0; i <= steps; i++) {
            const prog = i / steps;
            const x = centerX + dir * (gap + prog * span);
            const env = Math.sin(prog * Math.PI);
            const wave =
              Math.sin(prog * span * freq + speed) * 0.7 +
              Math.sin(prog * span * freq * 1.9 - speed * 1.3) * 0.3;
            const y = centerY + wave * layerAmp * env;
            if (i === 0) ctx2d.moveTo(x, y);
            else ctx2d.lineTo(x, y);
          }

          const grad = ctx2d.createLinearGradient(
            centerX + dir * gap,
            centerY,
            centerX + dir * (gap + span),
            centerY
          );
          grad.addColorStop(0, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0)`);
          grad.addColorStop(0.25, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alphaBase})`);
          grad.addColorStop(0.85, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alphaBase * 0.65})`);
          grad.addColorStop(1, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0)`);

          ctx2d.strokeStyle = grad;
          ctx2d.lineWidth = Math.max(1.5, (2.2 + vol * 2.5) * (1 - layer * 0.2));
          ctx2d.shadowColor = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.75)`;
          ctx2d.shadowBlur = 10 + vol * 14;
          ctx2d.stroke();
        });
      }
      ctx2d.shadowBlur = 0;
    }

    requestAnimationFrame(renderFrame);
  }
  requestAnimationFrame(renderFrame);

  // --------------------------------------------------------------------------
  // 10. UI EVENT LISTENERS & SSE CONNECTION
  // --------------------------------------------------------------------------
  function enterLiveMode() {
    audio.init();
    audio.setTone(state.tone);
    state.started = true;
    el.startOverlay.classList.add("hidden");
    el.videoFeed.classList.remove("dimmed");
  }

  function setPlayingMode(isOneHanded) {
    state.oneHanded = isOneHanded;
    document.body.classList.toggle("one-handed", isOneHanded);
    el.modeSegmented.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", (b.dataset.mode === "one-handed") === isOneHanded);
    });
  }

  async function toggleYoloOverlay() {
    try {
      const res = await fetch("/api/yolo-toggle", { method: "POST" });
      const data = await res.json();
      state.yoloEnabled = Boolean(data.yolo_enabled);
      el.yoloToggleBtn.textContent = state.yoloEnabled ? "YOLO: ON" : "YOLO: OFF";
      el.yoloToggleBtn.classList.toggle("off", !state.yoloEnabled);
    } catch (_) {}
  }

  el.btnPlayNow.addEventListener("click", enterLiveMode);
  el.btnStartTutorial.addEventListener("click", () => {
    enterLiveMode();
    startQuickTutorial();
  });
  el.btnStartSongs.addEventListener("click", () => {
    enterLiveMode();
    el.guidedSongsOverlay.classList.remove("hidden");
  });

  el.keySelect.addEventListener("change", (e) => {
    state.key = e.target.value;
    state.activeChordSig = "";
    rebuildLeftGuide();
  });

  el.toneSelect.addEventListener("change", (e) => {
    state.tone = e.target.value;
    state.activeChordSig = "";
    audio.setTone(state.tone);
  });

  el.guideToggle.addEventListener("click", () => {
    state.guideVisible = !state.guideVisible;
    el.leftGuidePanel.classList.toggle("hidden", !state.guideVisible);
    el.rightGuidePanel.classList.toggle("hidden", !state.guideVisible);
    el.guideToggle.textContent = state.guideVisible ? "Close Guide" : "Open Guide";
  });

  el.yoloToggleBtn.addEventListener("click", toggleYoloOverlay);
  el.btnHelpYolo.addEventListener("click", toggleYoloOverlay);

  el.helpButton.addEventListener("click", () => el.helpModal.classList.remove("hidden"));
  el.closeHelp.addEventListener("click", () => el.helpModal.classList.add("hidden"));
  el.helpModal.addEventListener("click", (e) => {
    if (e.target === el.helpModal) el.helpModal.classList.add("hidden");
  });

  el.modeSegmented.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    setPlayingMode(btn.dataset.mode === "one-handed");
  });

  el.btnPitchLower.addEventListener("click", () => {
    state.pitchLowerEnabled = !state.pitchLowerEnabled;
    el.btnPitchLower.classList.toggle("active", state.pitchLowerEnabled);
  });

  el.btnPitchRaise.addEventListener("click", () => {
    state.pitchRaiseEnabled = !state.pitchRaiseEnabled;
    el.btnPitchRaise.classList.toggle("active", state.pitchRaiseEnabled);
  });

  el.btnSkipTutorial.addEventListener("click", finishQuickTutorial);

  el.songTutorialToggleButton.addEventListener("click", () => {
    if (state.songModeActive) {
      closeSongTutorial();
    } else {
      el.guidedSongsOverlay.classList.remove("hidden");
    }
  });

  el.btnHelpGuidedSongs.addEventListener("click", () => {
    el.helpModal.classList.add("hidden");
    el.guidedSongsOverlay.classList.remove("hidden");
  });

  el.btnBackToSynth.addEventListener("click", () => {
    el.guidedSongsOverlay.classList.add("hidden");
  });

  document.querySelectorAll(".song-item-btn").forEach((btn) => {
    btn.addEventListener("click", () => openSongTutorial(btn.dataset.song));
  });

  el.tutorialModeToggle.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.songMyPace = btn.dataset.tmode === "mypace";
    el.tutorialModeToggle.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    state.songLastBeatTime = performance.now();
    renderSongCue();
  });

  el.tutorialPlayPauseButton.addEventListener("click", () => {
    state.songPlaying = !state.songPlaying;
    el.tutorialPlayPauseButton.textContent = state.songPlaying ? "❚❚" : "▶";
    if (!state.songPlaying) audio.stopAll(0.1);
    else {
      state.songLastBeatTime = performance.now();
      renderSongCue();
    }
  });

  el.tutorialTempoInput.addEventListener("change", (e) => {
    state.songBpm = Math.max(40, Math.min(200, Number(e.target.value) || 120));
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.key === "y" || e.key === "Y") toggleYoloOverlay();
    if (e.key === "Escape") {
      el.helpModal.classList.add("hidden");
      el.guidedSongsOverlay.classList.add("hidden");
    }
  });

  // Init guide & connect SSE stream from Python YOLO + MediaPipe backend
  rebuildLeftGuide();

  function connectSSE() {
    const es = new EventSource("/events");
    es.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        processTelemetry(data);
      } catch (_) {}
    };
    es.onerror = () => {
      es.close();
      setTimeout(connectSSE, 1000);
    };
  }
  connectSSE();
})();
