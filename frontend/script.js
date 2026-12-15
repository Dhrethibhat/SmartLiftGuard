const API_BASE = "http://127.0.0.1:8000";

let uploadedFilename = null;


// ELEMENTS

const videoFile = document.getElementById("videoFile");
const uploadButton = document.getElementById("uploadButton");
const processButton = document.getElementById("processButton");

const videoStatus = document.getElementById("videoStatus");
const processedVideo = document.getElementById("processedVideo");
const cameraMessage = document.getElementById("cameraMessage");

const accessResults = document.getElementById("accessResults");
const accessResultsBody = document.getElementById("accessResultsBody");


// DATE AND CLOCK

function updateClock() {

    const now = new Date();

    document.getElementById("date").textContent =
        now.toLocaleDateString("en-US", {
            month: "short",
            day: "numeric",
            year: "numeric"
        });

    document.getElementById("clock").textContent =
        now.toLocaleTimeString("en-US");
}

updateClock();

setInterval(updateClock, 1000);


// VIDEO EVENTS

processedVideo.addEventListener("loadedmetadata", function () {

    videoStatus.textContent =
        "Processed video loaded successfully. Click Play.";

});

processedVideo.addEventListener("error", function () {

    videoStatus.textContent =
        "Video playback failed. Check the backend video encoding.";

});


// SELECT VIDEO

videoFile.addEventListener("change", function () {

    uploadedFilename = null;

    processButton.disabled = true;

    processedVideo.pause();
    processedVideo.removeAttribute("src");
    processedVideo.load();

    processedVideo.style.display = "none";
    cameraMessage.style.display = "block";

    accessResults.style.display = "none";

    document.getElementById("framesProcessed").textContent = "0";
    document.getElementById("detectionsFound").textContent = "0";

    document.getElementById("total").textContent = "0";

    document.getElementById("lecturerCount").textContent = "0";
    document.getElementById("authorizedCount").textContent = "0";
    document.getElementById("studentCount").textContent = "0";
    document.getElementById("noIdCount").textContent = "0";

    if (videoFile.files.length > 0) {

        videoStatus.textContent =
            "Selected: " + videoFile.files[0].name;

    } else {

        videoStatus.textContent =
            "Waiting for video selection...";
    }

});


// UPLOAD VIDEO

uploadButton.addEventListener("click", async function () {

    if (!videoFile.files.length) {

        videoStatus.textContent =
            "Please select a video first.";

        return;
    }

    const formData = new FormData();

    formData.append("file", videoFile.files[0]);

    try {

        uploadButton.disabled = true;

        videoStatus.textContent = "Uploading video...";

        const response = await fetch(
            `${API_BASE}/upload-video`,
            {
                method: "POST",
                body: formData
            }
        );

        const result = await response.json();

        if (!response.ok) {

            throw new Error(
                result.detail || "Video upload failed."
            );
        }

        uploadedFilename = result.filename;

        processButton.disabled = false;

        videoStatus.textContent =
            "Video uploaded successfully! Click Process Video.";

    } catch (error) {

        videoStatus.textContent =
            "Upload error: " + error.message;

    } finally {

        uploadButton.disabled = false;
    }

});


// DISPLAY ACCESS RESULTS

function displayAccessResults(results) {

    accessResultsBody.innerHTML = "";

    if (!Array.isArray(results) || results.length === 0) {

        accessResultsBody.textContent =
            "No person access results returned by the backend.";

        accessResults.style.display = "block";

        return;
    }

    let lecturer = 0;
    let authorized = 0;
    let student = 0;
    let noId = 0;

    let allowed = 0;
    let blocked = 0;

    results.forEach(function (person, index) {

        const idType = person.id_type || "No ID";

        if (idType === "lecturer") {
            lecturer++;
        } else if (idType === "white_badge") {
            authorized++;
        } else if (idType === "student") {
            student++;
        } else {
            noId++;
        }

        if (person.access_decision === "ALLOWED") {
            allowed++;
        } else {
            blocked++;
        }

        const row = document.createElement("div");

        row.className = "access-result-row";

        const heading = document.createElement("h4");

        heading.textContent =
            `Person ${index + 1} - ${person.access_decision || "UNKNOWN"}`;

        const details = document.createElement("p");

        details.textContent =
            `ID: ${idType} | ` +
            `Uniform: ${
                person.uniform_detected || person.third_year_detected
                    ? "Detected"
                    : "Not detected"
            } | ` +
            `Wheelchair: ${
                person.wheelchair_detected ? "Yes" : "No"
            } | ` +
            `Siren: ${person.siren_status || "Unknown"}`;

        row.appendChild(heading);
        row.appendChild(details);

        accessResultsBody.appendChild(row);

    });


    // UPDATE COUNTS

    document.getElementById("total").textContent =
        results.length;

    document.getElementById("lecturerCount").textContent =
        lecturer;

    document.getElementById("authorizedCount").textContent =
        authorized;

    document.getElementById("studentCount").textContent =
        student;

    document.getElementById("noIdCount").textContent =
        noId;


    // UPDATE ACCESS CARD

    const accessTitle = document.getElementById("accessTitle");
    const accessMessage = document.getElementById("accessMessage");
    const checkIcon = document.getElementById("checkIcon");

    if (blocked > 0) {

        accessTitle.textContent = "ACCESS RESTRICTED";

        accessMessage.textContent =
            `${blocked} person(s) marked NOT ALLOWED`;

        checkIcon.textContent = "!";

    } else {

        accessTitle.textContent = "ACCESS ALLOWED";

        accessMessage.textContent =
            "All recorded decisions are ALLOWED";

        checkIcon.textContent = "✓";
    }


    // UPDATE HISTORY

    const historyBody = document.getElementById("historyBody");

    historyBody.innerHTML = "";

    results.forEach(function (person) {

        const tr = document.createElement("tr");

        const timeCell = document.createElement("td");
        timeCell.textContent = new Date().toLocaleTimeString();

        const decisionCell = document.createElement("td");

        decisionCell.textContent =
            person.access_decision || "UNKNOWN";

        decisionCell.className =
            person.access_decision === "ALLOWED"
                ? "allowed"
                : "blocked";

        const personCell = document.createElement("td");

        personCell.textContent =
            person.id_type || "Unknown person";

        const notesCell = document.createElement("td");

        notesCell.textContent =
            person.siren_status || "Unknown";

        tr.appendChild(timeCell);
        tr.appendChild(decisionCell);
        tr.appendChild(personCell);
        tr.appendChild(notesCell);

        historyBody.appendChild(tr);

    });

    accessResults.style.display = "block";

}


// PROCESS VIDEO

processButton.addEventListener("click", async function () {

    if (!uploadedFilename) {

        videoStatus.textContent =
            "Please upload a video first.";

        return;
    }

    try {

        processButton.disabled = true;
        uploadButton.disabled = true;

        document.getElementById("videoSystemStatus").textContent =
            "Processing";

        videoStatus.textContent =
            "Processing video using YOLO models. Please wait...";

        processedVideo.style.display = "none";

        const response = await fetch(
            `${API_BASE}/process-video/${encodeURIComponent(uploadedFilename)}`,
            {
                method: "POST"
            }
        );

        const result = await response.json();

        if (!response.ok) {

            throw new Error(
                result.detail || "Video processing failed."
            );
        }


        // LOAD FINAL PROCESSED VIDEO

        const videoURL =
            `${API_BASE}/processed-video/${encodeURIComponent(result.processed_video)}?t=${Date.now()}`;

        processedVideo.src = videoURL;

        processedVideo.style.display = "block";

        cameraMessage.style.display = "none";

        processedVideo.load();


        // STATISTICS

        document.getElementById("framesProcessed").textContent =
            result.frames_processed ?? 0;

        document.getElementById("detectionsFound").textContent =
            result.detections_found ?? 0;


        // ACCESS RESULTS

        displayAccessResults(result.access_results);


        document.getElementById("videoSystemStatus").textContent =
            "Completed";

        videoStatus.textContent =
            "Processing completed! Loading final processed video.";

    } catch (error) {

        videoStatus.textContent =
            "Processing error: " + error.message;

        document.getElementById("videoSystemStatus").textContent =
            "Error";

    } finally {

        processButton.disabled = false;
        uploadButton.disabled = false;
    }

});


// OLD DEMO BUTTON

const accessButton = document.getElementById("accessButton");

if (accessButton) {

    accessButton.disabled = true;

    accessButton.textContent =
        "Access decisions shown in results";
}