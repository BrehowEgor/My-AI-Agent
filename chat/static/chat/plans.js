const plans = [...document.querySelectorAll('[data-plan-card]')];

for (const plan of plans) {
  plan.addEventListener('click', event => {
    if (event.target.closest('a')) return;
    for (const card of plans) {
      const selected = card === plan;
      card.classList.toggle('highlighted', selected);
      card.querySelector('[data-plan-highlight]').setAttribute('aria-pressed', String(selected));
    }
  });
}
