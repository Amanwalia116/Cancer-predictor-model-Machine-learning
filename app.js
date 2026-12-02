// Only small helpers: keep slider + number box in sync, and fill example values.
const numbers = [...document.querySelectorAll("#form input[type=number]")];

numbers.forEach((num) => {
  const range = document.getElementById(num.id + "_range");
  range.addEventListener("input", () => (num.value = (+range.value).toFixed(4)));
  num.addEventListener("input", () => (range.value = num.value));
});

document.querySelectorAll("[data-preset]").forEach((chip) =>
  chip.addEventListener("click", () => {
    numbers.forEach((num) => {
      num.value = num.dataset[chip.dataset.preset];
      document.getElementById(num.id + "_range").value = num.value;
    });
  })
);
