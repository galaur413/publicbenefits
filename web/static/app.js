// Minimal JS for form enhancements
document.addEventListener("DOMContentLoaded", function() {
    const form = document.querySelector(".assessment-form");
    if (form) {
        form.addEventListener("submit", function() {
            const btn = form.querySelector(".submit-btn");
            btn.textContent = "Assessing...";
            btn.disabled = true;
        });
    }
});
