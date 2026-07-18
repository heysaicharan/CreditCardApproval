/* static/js/app.js
   Milestone 5, Activity 5.1: toggles the central dashboard views
   (Applicant Demographics Form / Model Performance / Dataset Insights). */

document.addEventListener("DOMContentLoaded", () => {
  const navItems = document.querySelectorAll(".nav-item[data-view]");
  const panels = document.querySelectorAll(".view-panel");

  navItems.forEach((item) => {
    item.addEventListener("click", () => {
      const targetView = item.getAttribute("data-view");

      navItems.forEach((n) => n.classList.remove("active"));
      item.classList.add("active");

      panels.forEach((panel) => {
        panel.classList.toggle("active", panel.id === targetView);
      });
    });
  });

  // Employment status toggle: disable "years employed" when unemployed
  const employmentSelect = document.getElementById("employment_status");
  const yearsEmployedInput = document.getElementById("years_employed");
  if (employmentSelect && yearsEmployedInput) {
    const syncEmploymentState = () => {
      const isUnemployed = employmentSelect.value === "unemployed";
      yearsEmployedInput.disabled = isUnemployed;
      if (isUnemployed) yearsEmployedInput.value = 0;
    };
    employmentSelect.addEventListener("change", syncEmploymentState);
    syncEmploymentState();
  }
});
