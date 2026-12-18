// Search stays in the reader's browser. The month list works without this script.
(() => {
  const controls = document.querySelector("#archive-search");
  const input = controls.querySelector("#query");
  const topic = controls.querySelector("#topic");
  const clear = controls.querySelector("button");
  const count = controls.querySelector('[role="status"]');
  const calendar = document.querySelector("#calendar");
  const results = document.querySelector("#matches");
  const dates = new Map(
    Array.from(calendar.querySelectorAll("time"), (time) => [
      time.dateTime,
      time,
    ]),
  );
  const normalize = (text) =>
    text
      .normalize("NFKD")
      .replace(/\p{M}/gu, "")
      .toLowerCase()
      .replace(/[^\p{L}\p{N}]+/gu, " ")
      .trim();
  const stories = JSON.parse(
    document.querySelector("#story-index").textContent,
  ).map(([date, position, title, category, outlets]) => {
    const time = dates.get(date);
    const month = time
      .closest("details")
      .querySelector("summary span").textContent;
    const key = normalize([title, category, outlets].join(" "));
    const dateKey = normalize([date, month, time.textContent].join(" "));
    return { date, position, title, category, outlets, key, dateKey, time };
  });

  function result(story) {
    const item = document.createElement("li");
    const link = document.createElement("a");
    link.href = story.date + ".html#story-" + story.position;
    const time = story.time.cloneNode(true);
    time.append(", " + story.date.slice(0, 4));
    const title = document.createElement("span");
    title.textContent = story.title;
    const source = document.createElement("small");
    source.textContent = [story.category, story.outlets]
      .filter(Boolean)
      .join(" · ");
    title.append(source);
    link.append(time, title);
    item.append(link);
    return item;
  }

  function update() {
    const query = input.value.trim();
    const normalized = normalize(query);
    const terms = normalized.split(" ").filter(Boolean);
    const iso = /^\d{4}-\d{2}(-\d{2})?$/.test(query);
    const named =
      /^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* (\d{1,2})(?: (\d{4}))?$/.exec(
        normalized,
      );
    function includes(story) {
      if (!query) return true;
      if (iso) return story.date.startsWith(query);
      if (named) {
        const [, month, day, year] = named;
        return (
          story.time.textContent.toLowerCase().startsWith(month) &&
          Number(story.date.slice(8)) === Number(day) &&
          (!year || story.date.startsWith(year))
        );
      }
      return (
        terms.length > 0 &&
        terms.every(
          (word) =>
            story.key.includes(word) ||
            story.dateKey.split(" ").some((part) => part.startsWith(word)),
        )
      );
    }
    const active = Boolean(query || topic.value);
    calendar.hidden = active;
    clear.hidden = results.hidden = !active;
    const matches = active
      ? stories.filter(
          (story) =>
            (!topic.value || story.category === topic.value) && includes(story),
        )
      : [];
    results.replaceChildren(...matches.map(result));
    count.textContent = !active
      ? stories.length + " stories across " + dates.size + " editions"
      : matches.length === 0
        ? "No matches. Try a different search."
        : matches.length + (matches.length === 1 ? " story" : " stories");
  }

  function filter() {
    update();
    // Preserve filters on Back without transmitting the query to the server.
    const params = new URLSearchParams();
    if (input.value.trim()) params.set("q", input.value.trim());
    if (topic.value) params.set("topic", topic.value);
    const hash = params.toString();
    if (location.protocol !== "file:") {
      history.replaceState(
        null,
        "",
        location.pathname + location.search + (hash ? "#" + hash : ""),
      );
    }
  }

  function restore() {
    const state = new URLSearchParams(location.hash.slice(1));
    input.value = (state.get("q") || "").slice(0, input.maxLength);
    topic.value = state.get("topic") || "";
    if (!topic.value) topic.value = "";
    update();
  }

  input.addEventListener("input", filter);
  topic.addEventListener("change", filter);
  clear.addEventListener("click", () => {
    input.value = topic.value = "";
    filter();
    input.focus();
  });
  window.addEventListener("hashchange", restore);
  restore();
  controls.hidden = false;
})();
