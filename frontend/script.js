
const cameraButton = document.getElementById("cameraButton");
const captureButton = document.getElementById("captureButton");
const fileInput = document.getElementById("fileInput");
const classifyButton = document.getElementById("classifyButton");

const emptyState = document.getElementById("emptyState");
const imagePreview = document.getElementById("imagePreview");
const cameraPreview = document.getElementById("cameraPreview");
const captureCanvas = document.getElementById("captureCanvas");

const message = document.getElementById("message");
const helperText = document.getElementById("helperText");
const apiStatus = document.getElementById("apiStatus");

const resultCard = document.getElementById("resultCard");
const predictedClass = document.getElementById("predictedClass");
const confidence = document.getElementById("confidence");
const scoresList = document.getElementById("scoresList");
const newClassificationButton = document.getElementById("newClassificationButton");
const clearHistoryButton = document.getElementById("clearHistoryButton");
const historyList = document.getElementById("historyList");
const historyEmpty = document.getElementById("historyEmpty");
const historyStatus = document.getElementById("historyStatus");

const HISTORY_STORAGE_KEY = "wastewise.predictionHistory.v1";
const HISTORY_LIMIT = 10;
const HISTORY_CLASSES = new Set([
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]);
const DEFAULT_HELPER_TEXT = helperText.textContent.trim();

let selectedFile = null;
let cameraStream = null;
let previewUrl = null;
let predictionHistory = loadPredictionHistory();


function setMessage(text, isError = false) {
    message.textContent = text;
    message.classList.toggle("error", isError);
}


function isValidHistoryEntry(entry) {
    return Boolean(
        entry &&
        typeof entry === "object" &&
        typeof entry.filename === "string" &&
        entry.filename.length > 0 &&
        HISTORY_CLASSES.has(entry.predictedClass) &&
        typeof entry.confidence === "number" &&
        Number.isFinite(entry.confidence) &&
        entry.confidence >= 0 &&
        entry.confidence <= 100 &&
        typeof entry.timestamp === "string" &&
        Number.isFinite(Date.parse(entry.timestamp))
    );
}


function loadPredictionHistory() {
    try {
        const savedHistory = window.localStorage.getItem(HISTORY_STORAGE_KEY);
        if (!savedHistory) return [];

        const parsedHistory = JSON.parse(savedHistory);
        if (!Array.isArray(parsedHistory)) {
            throw new Error("Prediction history is not a list.");
        }

        return parsedHistory
            .filter(isValidHistoryEntry)
            .slice(0, HISTORY_LIMIT);
    } catch (error) {
        historyStatus.textContent =
            "Saved history could not be read. New predictions will start a fresh history.";

        try {
            window.localStorage.removeItem(HISTORY_STORAGE_KEY);
        } catch (storageError) {
            // Storage can be disabled by browser settings; keep the page usable.
        }

        return [];
    }
}


function renderPredictionHistory() {
    clearHistoryButton.disabled = predictionHistory.length === 0;

    if (predictionHistory.length === 0) {
        historyEmpty.hidden = false;
        historyList.replaceChildren(historyEmpty);
        return;
    }

    const entries = document.createDocumentFragment();

    for (const entry of predictionHistory) {
        const row = document.createElement("article");
        row.className = "history-entry";

        const details = document.createElement("div");
        details.className = "history-entry-main";

        const filename = document.createElement("p");
        filename.className = "history-filename";
        filename.textContent = entry.filename;

        const category = document.createElement("p");
        category.className = "history-category";
        category.textContent = `Predicted: ${entry.predictedClass}`;

        details.append(filename, category);

        const metadata = document.createElement("div");
        metadata.className = "history-entry-meta";

        const score = document.createElement("p");
        score.className = "history-confidence";
        score.textContent = `${entry.confidence.toFixed(2)}% confidence`;

        const time = document.createElement("time");
        time.className = "history-time";
        time.dateTime = entry.timestamp;
        time.textContent = new Date(entry.timestamp).toLocaleString();

        metadata.append(score, time);
        row.append(details, metadata);
        entries.appendChild(row);
    }

    historyEmpty.hidden = true;
    historyList.replaceChildren(entries);
}


function savePredictionHistory() {
    try {
        window.localStorage.setItem(
            HISTORY_STORAGE_KEY,
            JSON.stringify(predictionHistory)
        );
        historyStatus.textContent = "";
    } catch (error) {
        historyStatus.textContent =
            "Browser storage is unavailable. History will last only for this session.";
    }
}


function addPredictionToHistory(data) {
    const filename = typeof data.filename === "string" && data.filename.trim()
        ? data.filename
        : selectedFile?.name || "Uploaded image";

    predictionHistory = [
        {
            filename,
            predictedClass: data.predicted_class,
            confidence: Number(data.confidence),
            timestamp: new Date().toISOString()
        },
        ...predictionHistory
    ].slice(0, HISTORY_LIMIT);

    renderPredictionHistory();
    savePredictionHistory();
}


function clearPredictionHistory() {
    if (!window.confirm("Clear all saved prediction history?")) return;

    predictionHistory = [];
    renderPredictionHistory();

    try {
        window.localStorage.removeItem(HISTORY_STORAGE_KEY);
        historyStatus.textContent = "Prediction history cleared.";
    } catch (error) {
        historyStatus.textContent =
            "History was cleared for this session, but browser storage is unavailable.";
    }
}


function isValidPredictionResponse(data) {
    return Boolean(
        data &&
        typeof data.predicted_class === "string" &&
        HISTORY_CLASSES.has(data.predicted_class) &&
        typeof data.confidence === "number" &&
        Number.isFinite(data.confidence) &&
        data.confidence >= 0 &&
        data.confidence <= 100 &&
        data.class_scores &&
        typeof data.class_scores === "object" &&
        !Array.isArray(data.class_scores) &&
        Object.values(data.class_scores).every(
            score => typeof score === "number" && Number.isFinite(score)
        )
    );
}


function stopCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    cameraPreview.srcObject = null;
    cameraPreview.hidden = true;
    captureButton.hidden = true;
    cameraButton.innerHTML = "<span>◎</span> Open camera";
}


function clearPreviewUrl() {
    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }
}


function showImage(file) {
    stopCamera();
    clearPreviewUrl();

    selectedFile = file;
    previewUrl = URL.createObjectURL(file);

    imagePreview.src = previewUrl;
    imagePreview.hidden = false;
    emptyState.hidden = true;

    classifyButton.disabled = false;
    resultCard.hidden = true;

    setMessage("");
    helperText.textContent = `Selected image: ${file.name}`;
}


function resetToEmpty() {
    stopCamera();
    clearPreviewUrl();

    selectedFile = null;
    fileInput.value = "";
    imagePreview.hidden = true;
    imagePreview.removeAttribute("src");
    emptyState.hidden = false;
    captureCanvas.width = 0;
    captureCanvas.height = 0;

    classifyButton.disabled = true;
    resultCard.hidden = true;
    predictedClass.textContent = "—";
    confidence.textContent = "—";
    scoresList.replaceChildren();
    helperText.textContent = DEFAULT_HELPER_TEXT;
    setMessage("");
}


async function checkApi() {
    try {
        const response = await fetch("/health");

        if (!response.ok) {
            throw new Error("API unavailable");
        }

        const data = await response.json();

        if (!data.model_loaded) {
            throw new Error("Model is not loaded");
        }

        apiStatus.textContent = "API connected";
        apiStatus.className = "status-dot online";
    } catch (error) {
        apiStatus.textContent = "API unavailable";
        apiStatus.className = "status-dot offline";
    }
}


async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
        setMessage(
            "Camera access is unavailable. Use localhost or HTTPS and a supported browser.",
            true
        );
        return;
    }

    try {
        stopCamera();
        clearPreviewUrl();

        selectedFile = null;
        fileInput.value = "";
        imagePreview.hidden = true;
        emptyState.hidden = true;
        resultCard.hidden = true;
        classifyButton.disabled = true;

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: { ideal: "environment" }
            },
            audio: false
        });

        cameraPreview.srcObject = cameraStream;
        cameraPreview.hidden = false;
        captureButton.hidden = false;

        cameraButton.innerHTML = "<span>×</span> Close camera";
        helperText.textContent = "Position the waste item inside the camera frame.";
        setMessage("");
    } catch (error) {
        stopCamera();
        emptyState.hidden = false;

        setMessage(
            "Unable to access the camera. Check browser permissions and try again.",
            true
        );
    }
}


function capturePhoto() {
    if (!cameraStream || !cameraPreview.videoWidth) {
        setMessage("Camera is not ready yet.", true);
        return;
    }

    captureCanvas.width = cameraPreview.videoWidth;
    captureCanvas.height = cameraPreview.videoHeight;

    const context = captureCanvas.getContext("2d");
    context.drawImage(
        cameraPreview,
        0,
        0,
        captureCanvas.width,
        captureCanvas.height
    );

    captureCanvas.toBlob(blob => {
        if (!blob) {
            setMessage("Unable to capture the image.", true);
            return;
        }

        const file = new File(
            [blob],
            `camera-capture-${Date.now()}.jpg`,
            { type: "image/jpeg" }
        );

        showImage(file);
    }, "image/jpeg", 0.92);
}


async function classifyImage() {
    if (!selectedFile) {
        setMessage("Please select or capture an image first.", true);
        return;
    }

    classifyButton.disabled = true;
    classifyButton.textContent = "Analyzing...";
    resultCard.hidden = true;
    setMessage("Please wait while the model analyzes your image.");

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        let data;
        try {
            data = await response.json();
        } catch (error) {
            throw new Error("The server returned an invalid response.");
        }

        if (!response.ok) {
            const errorDetail = typeof data?.detail === "string"
                ? data.detail
                : "Prediction failed.";
            throw new Error(errorDetail);
        }
        if (!isValidPredictionResponse(data)) {
            throw new Error("The server returned incomplete prediction data.");
        }

        displayResult(data);
        addPredictionToHistory(data);
        setMessage("Classification completed successfully.");
    } catch (error) {
        setMessage(error.message || "Unable to connect to the API.", true);
    } finally {
        classifyButton.disabled = !selectedFile;
        classifyButton.innerHTML = 'Classify waste <span>→</span>';
    }
}


function displayResult(data) {
    predictedClass.textContent = data.predicted_class;
    confidence.textContent = `${data.confidence}%`;

    scoresList.replaceChildren();

    const sortedScores = Object.entries(data.class_scores)
        .sort((a, b) => b[1] - a[1]);

    for (const [name, score] of sortedScores) {
        const row = document.createElement("div");
        row.className = "score-row";

        const info = document.createElement("div");
        info.className = "score-info";

        const label = document.createElement("span");
        label.className = "score-name";
        label.textContent = name;

        const value = document.createElement("span");
        value.className = "score-value";
        value.textContent = `${score.toFixed(2)}%`;

        info.append(label, value);

        const track = document.createElement("div");
        track.className = "score-track";

        const fill = document.createElement("div");
        fill.className = "score-fill";
        fill.style.width = `${Math.min(100, Math.max(0, score))}%`;

        track.appendChild(fill);
        row.append(info, track);
        scoresList.appendChild(row);
    }

    resultCard.hidden = false;
    resultCard.scrollIntoView({
        behavior: "smooth",
        block: "nearest"
    });
}


cameraButton.addEventListener("click", () => {
    if (cameraStream) {
        resetToEmpty();
        setMessage("Camera closed.");
    } else {
        startCamera();
    }
});

captureButton.addEventListener("click", capturePhoto);

newClassificationButton.addEventListener("click", resetToEmpty);
clearHistoryButton.addEventListener("click", clearPredictionHistory);

fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
        setMessage("Please select a valid image file.", true);
        fileInput.value = "";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        setMessage("Image size must not exceed 10 MB.", true);
        fileInput.value = "";
        return;
    }

    showImage(file);
    fileInput.value = "";
});

classifyButton.addEventListener("click", classifyImage);

renderPredictionHistory();

window.addEventListener("beforeunload", () => {
    stopCamera();
    clearPreviewUrl();
});

checkApi();
