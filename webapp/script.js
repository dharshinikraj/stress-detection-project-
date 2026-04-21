let recordedBlob = null;
let recordedMimeType = "audio/webm";

const uploadInput = document.getElementById("upload");
const fileName = document.getElementById("fileName");
const result = document.getElementById("result");
const stressMeter = document.getElementById("stressMeter");
const stressMeterText = document.getElementById("stressMeterText");
const stressValue = document.getElementById("stressValue");
const scoreRing = document.getElementById("scoreRing");
const statusPill = document.getElementById("statusPill");
const recordButton = document.getElementById("record");
const stopButton = document.getElementById("stop");
const predictButton = document.getElementById("predict");
const dropzone = document.getElementById("dropzone");

let recordingStream;
let recordingContext;
let sourceNode;
let processorNode;
let pcmChunks = [];
let recordedSampleRate = 48000;
const PREDICT_ENDPOINT = window.location.protocol === "file:"
    ? "http://127.0.0.1:5000/predict"
    : "/predict";

function setStatus(state, message) {
    if (!statusPill) {
        return;
    }

    statusPill.textContent = message;
    statusPill.dataset.state = state;
}

function setResult(message) {
    result.textContent = message;
}

function setStressMeter(score) {
    const safeScore = Math.max(0, Math.min(100, Number(score) || 0));

    if (stressMeter) {
        stressMeter.value = safeScore;
    }

    if (scoreRing) {
        scoreRing.style.setProperty("--score", safeScore);
    }

    if (stressValue) {
        stressValue.textContent = safeScore.toFixed(0);
    }

    if (stressMeterText) {
        stressMeterText.textContent = "Stress level: " + safeScore.toFixed(1) + " / 100";
    }
}

function setFileLabel(file) {
    if (!fileName) {
        return;
    }

    fileName.textContent = file ? file.name : "No file selected";
}

function setButtonState(isRecording) {
    recordButton.disabled = isRecording;
    stopButton.disabled = !isRecording;
    predictButton.disabled = isRecording;

    if (dropzone) {
        dropzone.classList.toggle("is-active", isRecording);
    }
}

function syncUploadSelection(file) {
    if (!file || (file.type && file.type !== "audio/wav" && !file.name.toLowerCase().endsWith(".wav"))) {
        return;
    }

    const transfer = new DataTransfer();
    transfer.items.add(file);
    uploadInput.files = transfer.files;
    setFileLabel(file);
}

function writeString(view, offset, str) {
    for (let index = 0; index < str.length; index += 1) {
        view.setUint8(offset + index, str.charCodeAt(index));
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
    for (let index = 0; index < samples.length; index += 1, offset += 2) {
        view.setInt16(offset, samples[index], true);
    }

    return buffer;
}

function mergePcmChunks(chunks) {
    const totalLength = chunks.reduce(function (sum, chunk) {
        return sum + chunk.length;
    }, 0);

    const merged = new Float32Array(totalLength);
    let offset = 0;

    chunks.forEach(function (chunk) {
        merged.set(chunk, offset);
        offset += chunk.length;
    });

    return merged;
}

function floatToInt16(floatSamples) {
    const pcm16 = new Int16Array(floatSamples.length);
    for (let index = 0; index < floatSamples.length; index += 1) {
        const sample = Math.max(-1, Math.min(1, floatSamples[index]));
        pcm16[index] = sample < 0 ? sample * 0x8000 : sample * 0x7FFF;
    }
    return pcm16;
}

recordButton.onclick = async function () {
    try {
        setStatus("recording", "Recording");
        setButtonState(true);

        recordingStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                echoCancellation: false,
                noiseSuppression: false,
                autoGainControl: false,
                channelCount: 1,
                sampleRate: 48000
            }
        });

        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        if (!AudioContextClass) {
            throw new Error("Web Audio API is not supported in this browser.");
        }

        recordingContext = new AudioContextClass({ sampleRate: 48000 });
        recordedSampleRate = recordingContext.sampleRate || 48000;
        sourceNode = recordingContext.createMediaStreamSource(recordingStream);
        processorNode = recordingContext.createScriptProcessor(4096, 1, 1);

        pcmChunks = [];
        recordedBlob = null;
        recordedMimeType = "audio/wav";

        processorNode.onaudioprocess = function (event) {
            if (!event.inputBuffer || event.inputBuffer.numberOfChannels < 1) {
                return;
            }

            const channel = event.inputBuffer.getChannelData(0);
            pcmChunks.push(new Float32Array(channel));
        };

        sourceNode.connect(processorNode);
        processorNode.connect(recordingContext.destination);

        setResult("Recording in progress. Speak clearly, then stop when finished.");
    } catch (error) {
        setStatus("error", "Microphone blocked");
        setResult("Microphone access failed. Check browser permissions and try again.");
        setStressMeter(0);
        if (recordingStream) {
            recordingStream.getTracks().forEach(function (track) {
                track.stop();
            });
        }
        setButtonState(false);
    }
};

stopButton.onclick = function () {
    if (!recordingContext) {
        return;
    }

    if (sourceNode) {
        sourceNode.disconnect();
    }

    if (processorNode) {
        processorNode.disconnect();
        processorNode.onaudioprocess = null;
    }

    if (recordingStream) {
        recordingStream.getTracks().forEach(function (track) {
            track.stop();
        });
    }

    recordingContext.close();
    recordingContext = null;

    if (!pcmChunks.length) {
        setStatus("error", "No audio captured");
        setResult("No audio was captured. Please try recording again.");
        setButtonState(false);
        return;
    }

    const mergedSamples = mergePcmChunks(pcmChunks);
    const pcm16 = floatToInt16(mergedSamples);
    const wavBuffer = encodeWav(pcm16, 1, recordedSampleRate);
    recordedBlob = new Blob([wavBuffer], { type: "audio/wav" });
    recordedMimeType = "audio/wav";
    pcmChunks = [];

    setStatus("ready", "Recording ready");
    setResult("Recording ready. Click Analyze audio.");
    predictButton.disabled = false;
    recordButton.disabled = false;
    stopButton.disabled = true;
};

predictButton.onclick = async function () {
    let audioToSend;

    if (uploadInput.files.length > 0) {
        audioToSend = uploadInput.files[0];
    } else if (recordedBlob) {
        audioToSend = new File([recordedBlob], "recording.wav", { type: "audio/wav" });
    } else {
        setStatus("idle", "No audio selected");
        setResult("Please upload or record audio first.");
        return;
    }

    const formData = new FormData();
    formData.append("audio", audioToSend, audioToSend.name);

    try {
        setStatus("analyzing", "Analyzing audio");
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

        const confidenceSuffix = data.confidence !== undefined ? ` (${data.confidence}% confidence)` : "";
        setStatus("ready", data.prediction);
        setResult("Prediction: " + data.prediction + confidenceSuffix + " | Stress score: " + stressScore.toFixed(1) + "/100");
    } catch (error) {
        setStatus("error", "Prediction failed");
        setResult("Request failed: " + (error.message || "Unknown error"));
        setStressMeter(0);
    }
};

uploadInput.addEventListener("change", function () {
    setFileLabel(uploadInput.files[0]);

    if (uploadInput.files.length > 0) {
        setStatus("ready", "File loaded");
        setResult("File loaded. Click Analyze audio.");
    }
});

if (dropzone) {
    ["dragenter", "dragover"].forEach(function (eventName) {
        dropzone.addEventListener(eventName, function (event) {
            event.preventDefault();
            event.stopPropagation();
            dropzone.classList.add("is-drop-target");
        });
    });

    ["dragleave", "dragend", "drop"].forEach(function (eventName) {
        dropzone.addEventListener(eventName, function (event) {
            event.preventDefault();
            event.stopPropagation();
            dropzone.classList.remove("is-drop-target");
        });
    });

    dropzone.addEventListener("drop", function (event) {
        const droppedFile = event.dataTransfer && event.dataTransfer.files ? event.dataTransfer.files[0] : null;

        if (!droppedFile) {
            return;
        }

        if (!droppedFile.name.toLowerCase().endsWith(".wav") && droppedFile.type !== "audio/wav") {
            setStatus("error", "Only WAV files supported");
            setResult("Please drop a .wav file.");
            return;
        }

        syncUploadSelection(droppedFile);
        setStatus("ready", "File loaded");
        setResult("File loaded. Click Analyze audio.");
    });
}

setButtonState(false);
setStressMeter(0);