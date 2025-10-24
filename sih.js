// Show section function
function showSection(sectionId) {
    document.querySelectorAll("section").forEach((section) => {
        section.classList.add("hidden");
    });
    document.getElementById(sectionId).classList.remove("hidden");

    if (sectionId === "pharmacy") {
        renderPharmacy();
    } else if (sectionId === "records") {
        fetchRecordsAndRender();
    }
}

// Add new health record
async function addRecord() {
    const condition = prompt("Enter condition/diagnosis:");
    if (!condition) return;

    const medication = prompt("Enter prescribed medication:");
    if (!medication) return;

    const recordItem = document.createElement("div");
    recordItem.className = "record-item";

    try {
        const response = await fetch("http://localhost:4000/api/records", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ condition, medication }),
        });

        if (!response.ok) {
            throw new Error("Failed to add record.");
        }

        const newRecord = await response.json();
        const recordsList = document.getElementById("records-list");

        recordItem.innerHTML = `
            <h3>${newRecord.condition_name}</h3>
            <p class="record-date">Date: ${newRecord.record_date}</p>
            <div class="medication">
                <strong data-i18n="medication">Medication Prescribed:</strong>
                <span>${newRecord.medication}</span>
            </div>
        `;

        recordsList.insertBefore(recordItem, recordsList.firstChild);
        alert("Record added successfully!");
    } catch (error) {
        console.error("Failed to add record:", error);
        alert("Error adding record. Please try again.");
    }
}

// Render pharmacy table
async function renderPharmacy() {
    const searchTerm = document.getElementById("search")?.value.toLowerCase() || "";
    const tableBody = document.getElementById("pharmacy-table");
    if (!tableBody) return;

    try {
        const response = await fetch("http://localhost:4000/api/pharmacy");
        const pharmacyData = await response.json();

        const filteredData = pharmacyData.filter(
            (item) =>
                item.medicine.toLowerCase().includes(searchTerm) ||
                item.pharmacy.toLowerCase().includes(searchTerm)
        );

        tableBody.innerHTML = filteredData
            .map((item) => {
                let statusClass = "status-badge ";
                switch (item.status) {
                    case "In Stock":
                        statusClass += "status-in-stock";
                        break;
                    case "Low Stock":
                        statusClass += "status-low-stock";
                        break;
                    case "Out of Stock":
                        statusClass += "status-out-stock";
                        break;
                }
                return `
                    <tr>
                        <td>${item.medicine}</td>
                        <td>${item.pharmacy}</td>
                        <td><span class="${statusClass}">${item.status}</span></td>
                    </tr>
                `;
            })
            .join("");
    } catch (error) {
        console.error("Failed to fetch pharmacy data:", error);
        tableBody.innerHTML = `<tr><td colspan="3">Failed to load data. Please try again later.</td></tr>`;
    }
}

// Fetch and display existing records
async function fetchRecordsAndRender() {
    const recordsList = document.getElementById("records-list");
    recordsList.innerHTML = ""; // Clear existing records

    try {
        const response = await fetch("http://localhost:4000/api/records");
        if (!response.ok) {
            throw new Error("Failed to fetch records.");
        }
        const records = await response.json();
        records.forEach((record) => {
            const recordItem = document.createElement("div");
            recordItem.className = "record-item";
            recordItem.innerHTML = `
                <h3>${record.condition_name}</h3>
                <p class="record-date">Date: ${record.record_date}</p>
                <div class="medication">
                    <strong data-i18n="medication">Medication Prescribed:</strong>
                    <span>${record.medication}</span>
                </div>
            `;
            recordsList.appendChild(recordItem);
        });
    } catch (error) {
        console.error("Failed to fetch records:", error);
        recordsList.innerHTML = "<p>Failed to load records. Please try again.</p>";
    }
}

// 🌐 Google Translate API Integration
const apiKey = "AIzaSyAC5U1_HDwL5JEhXbm2QVe7Ghnp2VV8gx4";

async function translateText(text, targetLang) {
    const url = `https://translation.googleapis.com/language/translate/v2?key=${apiKey}`;
    try {
        const response = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                q: text,
                source: "en",
                target: targetLang,
                format: "text",
            }),
        });
        const data = await response.json();
        return data.data.translations[0].translatedText;
    } catch (err) {
        console.error("Translation failed:", err);
        return text; // fallback
    }
}

async function applyTranslations(lang) {
    const elements = document.querySelectorAll("[data-i18n]");
    for (const el of elements) {
        const originalText = el.dataset.original || el.innerText;
        if (!el.dataset.original) el.dataset.original = originalText;
        if (lang === "en") {
            el.innerText = el.dataset.original;
            continue;
        }
        const translated = await translateText(el.dataset.original, lang);
        el.innerHTML = translated;
    }
}

document.getElementById("language-selector").addEventListener("change", (e) => {
    const lang = e.target.value;
    applyTranslations(lang);
});

// ================== Symptom Checker Inline ==================
document.addEventListener("DOMContentLoaded", function () {
    showSection("home");

    const symptomForm = document.querySelector(".symptom-form");
    if (symptomForm) {
        // Create result div if not exists
        let resultDiv = document.getElementById("symptom-result");
        if (!resultDiv) {
            resultDiv = document.createElement("div");
            resultDiv.id = "symptom-result";
            resultDiv.className = "mt-4 text-blue-600";
            symptomForm.appendChild(resultDiv);
        }

        symptomForm.addEventListener("submit", function (e) {
            e.preventDefault(); // Prevent page reload

            const symptoms = document.querySelector(".symptom-textarea").value.trim();
            const age = document.querySelector(".form-input:nth-of-type(1)").value.trim();
            const village = document.querySelector(".form-input:nth-of-type(2)").value.trim();

            if (!symptoms) {
                alert("Please enter your symptoms.");
                return;
            }

            // ✅ Display result inline
            resultDiv.innerHTML = `
                <h3>Symptom Analysis Result:</h3>
                <p><strong>Symptoms:</strong> ${symptoms}</p>
                <p><strong>Age:</strong> ${age}</p>
                <p><strong>Village/Area:</strong> ${village}</p>
                <p>This is a placeholder for AI-powered analysis. Integration with your backend AI can replace this content.</p>
            `;
        });
    }
});
