let recordedBlob = null;
let recordedMimeType = "audio/webm";

const uploadInput = document.getElementById("upload");
const result = document.getElementById("result");
const stressMeter = document.getElementById("stressMeter");
const stressMeterText = document.getElementById("stressMeterText");
const recordButton = document.getElementById("record");
const stopButton = document.getElementById("stop");
const predictButton = document.getElementById("predict");

let mediaRecorder;
let audioChunks = [];
const PREDICT_ENDPOINT = window.location.protocol === "file:"
    ? "http://127.0.0.1:5000/predict"
    : "/predict";

function setResult(message) {
    result.innerText = message;
}

function setStressMeter(score) {
    const safeScore = Math.max(0, Math.min(100, Number(score) || 0));
    if (stressMeter) {
        stressMeter.value = safeScore;
    }
    if (stressMeterText) {
        stressMeterText.innerText = "Stress Level: " + safeScore.toFixed(1) + " / 100";
    }
}

// ── WAV encoder helpers ────────────────────────────────────────────────────────

function writeString(view, offset, str) {
    for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
    }
}

function encodeWav(samples, numChannels, sampleRate) {
    const bitsPerSample = 16;
    const byteRate = sampleRate * numChannels * bitsPerSample / 8;
    const blockAlign = numChannels * bitsPerSample / 8;
    const dataSize = samples.length * 2;
    const buffer = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buffer);

    writeString(view, 0, "RIFF");
    view.setUint32(4, 36 + dataSize, true);
    writeString(view, 8, "WAVE");
    writeString(view, 12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, byteRate, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, bitsPerSample, true);
    writeString(view, 36, "data");
    view.setUint32(40, dataSize, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
        view.setInt16(offset, samples[i], true);
    }
    return buffer;
}

async function blobToWavBlob(blob) {
    const arrayBuffer = await blob.arrayBuffer();
    const audioContext = new AudioContext();
    const audioBuffer = await audioContext.decodeAudioData(arrayBuffer);
    await audioContext.close();

    const numFrames = audioBuffer.length;
    const sampleRate = audioBuffer.sampleRate;

    // Mix down to mono
    const monoData = new Float32Array(numFrames);
    for (let ch = 0; ch < audioBuffer.numberOfChannels; ch++) {
        const channelData = audioBuffer.getChannelData(ch);
        for (let i = 0; i < numFrames; i++) {
            monoData[i] += channelData[i] / audioBuffer.numberOfChannels;
        }
    }

    // Convert float32 → int16
    const pcm16 = new Int16Array(numFrames);
    for (let i = 0; i < numFrames; i++) {
        const s = Math.max(-1, Math.min(1, monoData[i]));
        pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
    }

    const wavBuffer = encodeWav(pcm16, 1, sampleRate);
    return new Blob([wavBuffer], { type: "audio/wav" });
}

// ── Recording ──────────────────────────────────────────────────────────────────

recordButton.onclick = async function () {

    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

        const preferredMimeTypes = [
            "audio/webm;codecs=opus",
            "audio/webm",
            "audio/ogg;codecs=opus",
            "audio/ogg"
        ];

        const supportedMimeType = preferredMimeTypes.find(function (type) {
            return MediaRecorder.isTypeSupported(type);
        });

        mediaRecorder = supportedMimeType
            ? new MediaRecorder(stream, { mimeType: supportedMimeType })
            : new MediaRecorder(stream);

        audioChunks = [];
        recordedBlob = null;

        mediaRecorder.ondataavailable = function (event) {
            if (event.data && event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        mediaRecorder.onstop = function () {
            recordedMimeType = mediaRecorder.mimeType || "audio/webm";
            recordedBlob = new Blob(audioChunks, { type: recordedMimeType });
            stream.getTracks().forEach(function (track) {
                track.stop();
            });
            setResult("Recording ready. Click Predict Stress.");
        };

        mediaRecorder.start();
        setResult("Recording...");
    } catch (error) {
        setResult("Microphone access failed");
        setStressMeter(0);
    }

};


stopButton.onclick = function () {

    if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
    }

};


predictButton.onclick = async function () {

    let audioToSend;

    if (uploadInput.files.length > 0) {

        audioToSend = uploadInput.files[0];

    } else if (recordedBlob) {

        try {
            setResult("Converting recording to WAV...");
            const wavBlob = await blobToWavBlob(recordedBlob);
            audioToSend = new File([wavBlob], "recording.wav", { type: "audio/wav" });
        } catch (convErr) {
            setResult("Failed to convert recording: " + (convErr.message || convErr));
            return;
        }

    } else {

        setResult("Please upload or record audio first");
        return;

    }

    const formData = new FormData();
    formData.append("audio", audioToSend, audioToSend.name);

    try {

        setResult("Sending audio for prediction...");

        const response = await fetch(PREDICT_ENDPOINT, {
            method: "POST",
            headers: {
                "Accept": "application/json"
            },
            body: formData
        });

        if (!response.ok) {
            let message = "Request failed";
            const contentType = response.headers.get("content-type") || "";

            if (contentType.includes("application/json")) {
                const errorJson = await response.json();
                message = errorJson.error || JSON.stringify(errorJson);
            } else {
                const errorText = await response.text();
                if (errorText) {
                    message = errorText;
                }
            }

            throw new Error(message);
        }

        const data = await response.json();

        if (!data || !data.prediction) {
            throw new Error("Invalid server response");
        }

        const stressScore = data.stress_score !== undefined ? Number(data.stress_score) : 0;
        setStressMeter(stressScore);

        const conf = data.confidence !== undefined ? ` (${data.confidence}% confidence)` : "";
        setResult("Prediction: " + data.prediction + conf + " | Stress Score: " + stressScore.toFixed(1) + "/100");

    } catch (error) {

        setResult("Request failed: " + (error.message || "Unknown error"));
        setStressMeter(0);

    }

};