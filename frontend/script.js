const API_BASE = window.location.origin;

const occasionInput = document.getElementById("occasionInput");
const searchBtn = document.getElementById("searchBtn");
const productGrid = document.getElementById("productGrid");
const loadingState = document.getElementById("loadingState");
const loadingOccasion = document.getElementById("loadingOccasion");
const resultsHeader = document.getElementById("resultsHeader");
const resultOccasion = document.getElementById("resultOccasion");
const resultCount = document.getElementById("resultCount");
const emptyState = document.getElementById("emptyState");
const sortBtns = document.querySelectorAll(".sort-btn");

let currentProducts = [];
let currentOccasion = "";

// Enable/disable search button based on input
occasionInput.addEventListener("input", () => {
    searchBtn.disabled = occasionInput.value.trim().length === 0;
});

// Search on Enter key
occasionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && occasionInput.value.trim()) {
        performSearch(occasionInput.value.trim());
    }
});

// Search on button click
searchBtn.addEventListener("click", () => {
    const val = occasionInput.value.trim();
    if (val) performSearch(val);
});

// Suggestion chips
document.querySelectorAll(".suggestion-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
        const occasion = chip.dataset.occasion;
        occasionInput.value = occasion;
        searchBtn.disabled = false;
        performSearch(occasion);
    });
});

// Sort controls
sortBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
        sortBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        sortAndRender(btn.dataset.sort);
    });
});

function sortAndRender(sortBy) {
    let sorted = [...currentProducts];
    switch (sortBy) {
        case "price-low":
            sorted.sort((a, b) => parseFloat(a.price) - parseFloat(b.price));
            break;
        case "price-high":
            sorted.sort((a, b) => parseFloat(b.price) - parseFloat(a.price));
            break;
        default:
            sorted.sort((a, b) => b.score - a.score);
    }
    renderProducts(sorted);
}

async function performSearch(occasion) {
    // Show loading
    loadingState.style.display = "block";
    resultsHeader.style.display = "none";
    productGrid.innerHTML = "";
    emptyState.style.display = "none";
    loadingOccasion.textContent = occasion;

    // Smooth scroll to results
    document.getElementById("resultsSection").scrollIntoView({
        behavior: "smooth",
        block: "start",
    });

    try {
        const res = await fetch(
            `${API_BASE}/api/recommend?occasion=${encodeURIComponent(occasion)}&top_n=30`
        );
        const data = await res.json();

        loadingState.style.display = "none";

        currentProducts = data.products;
        currentOccasion = data.occasion;

        if (data.products.length === 0) {
            emptyState.style.display = "block";
            return;
        }

        resultsHeader.style.display = "flex";
        resultOccasion.textContent = data.occasion;
        resultCount.textContent = `${data.count} product${data.count !== 1 ? "s" : ""} recommended`;

        // Reset sort to relevance
        sortBtns.forEach((b) => b.classList.remove("active"));
        document.querySelector('[data-sort="score"]').classList.add("active");

        renderProducts(data.products);
    } catch (err) {
        loadingState.style.display = "none";
        emptyState.style.display = "block";
        console.error("Recommendation fetch failed:", err);
    }
}

function renderProducts(products) {
    productGrid.innerHTML = "";

    products.forEach((product, index) => {
        const card = document.createElement("div");
        card.className = "product-card";
        card.style.animationDelay = `${index * 0.05}s`;

        const discountBadge =
            product.discount && parseFloat(product.discount) > 0
                ? `<span class="card-discount">-${product.discount}%</span>`
                : "";

        const scoreBadge = product.score
            ? `<span class="card-score">${Math.round(product.score * 100)}% match</span>`
            : "";

        const imageHtml = product.image
            ? `<img src="${escapeHtml(product.image)}" alt="${escapeHtml(product.title)}" loading="lazy" onerror="this.parentElement.innerHTML='<div class=placeholder-img>Gift</div>'">`
            : `<div class="placeholder-img">Gift</div>`;

        const categoryName = product.slug
            ? product.slug.split("-")[0]
            : "Product";

        const priceNum = parseFloat(product.price) || 0;

        card.innerHTML = `
            <div class="card-image">
                ${imageHtml}
                ${scoreBadge}
                ${discountBadge}
            </div>
            <div class="card-body">
                <div class="card-category">${escapeHtml(product.brand || categoryName)}</div>
                <div class="card-title">${escapeHtml(product.title)}</div>
                <div class="card-description">${escapeHtml(
                    product.short_description || product.description
                )}</div>
                <div class="card-footer">
                    <div class="card-price">
                        <span class="currency">₹</span>${priceNum.toLocaleString("en-IN")}
                    </div>
                    <div class="card-brand">${escapeHtml(product.brand || "")}</div>
                </div>
            </div>
        `;

        productGrid.appendChild(card);
    });
}

function escapeHtml(str) {
    if (!str) return "";
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}
