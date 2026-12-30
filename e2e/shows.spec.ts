import { expect, test } from "./fixtures";

const showId = "show_0123456789abcdef";
const sourceId = "pod_0123456789abcdef";
const digestId = "digest_" + "1".repeat(32);
const date = "2026-03-08T16:00:00+00:00";

type Topic = { id: string; name: string; status: string; questions: string[]; created_at: string; updated_at: string };

function clip(n: number, reason: string | null) {
  return {
    digest_id: digestId, claim_id: `claim_${n}`, source_id: sourceId, title: "Paper Boat Workshop",
    published_at: date, text: `Point ${n}: two even folds keep the hull level. <img src=x>`, start: 60 * n, end: 60 * n + 8,
    evidence_lines: [n], importance: 3, relevance: reason ? 3 : null, reason, rating: null as string | null, vote_topic_id: null as string | null,
  };
}

test.use({ timezoneId: "America/Los_Angeles" });

/** Serve one show whose clips appear under the first topic once it has been checked. */
async function mockShows(page) {
  const state = { topics: [] as Topic[], matched: false, failMatch: false, summaries: [] as object[], bodies: [] as object[] };
  await page.addInitScript(() => {
    sessionStorage.setItem("yt_rag_intro_seen", "1");
    HTMLMediaElement.prototype.play = async function () { this.dataset.played = "yes"; };
  });
  await page.route(/^https?:/, (route) => new URL(route.request().url()).hostname === "127.0.0.1"
    ? route.fallback() : route.fulfill({ body: "" }));
  await page.route("**/v1/videos", (route) => route.fulfill({
    json: {
      ok: true, videos: [{
        video_id: sourceId, title: "Paper Boat Workshop", source_type: "podcast",
        source: { platform: "podcast", local_media_path: "synthetic.mp3" },
      }],
    },
  }));
  // One second of silence, so that the player has something to load.
  const wav = Buffer.alloc(8044);
  wav.write("RIFF", 0); wav.writeUInt32LE(8036, 4); wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(8000, 24); wav.writeUInt32LE(8000, 28); wav.writeUInt16LE(1, 32); wav.writeUInt16LE(8, 34);
  wav.write("data", 36); wav.writeUInt32LE(8000, 40); wav.fill(128, 44);
  await page.route("**/v1/sources/*/media", (route) => route.fulfill({ contentType: "audio/wav", body: wav }));
  await page.route("**/v1/release-summaries", (route) => {
    if (route.request().method() === "POST") {
      const { source_id } = route.request().postDataJSON();
      const summary = { source_id, status: "queued", title: "Paper Sails", published_at: date, error: null };
      state.summaries.push(summary);
      return route.fulfill({ status: 202, json: { ok: true, summary } });
    }
    return route.fulfill({ json: { ok: true, summaries: state.summaries } });
  });
  await page.route("**/v1/topics", (route) => {
    if (route.request().method() === "POST") {
      const body = route.request().postDataJSON();
      state.bodies.push(body);
      const topic = state.topics.find((row) => row.id === body.id);
      if (topic) Object.assign(topic, body);
      else state.topics.push({ id: `t${state.topics.length}`, questions: [], status: "approved", created_at: date, updated_at: date, ...body });
      return route.fulfill({ json: { ok: true, topic: topic || state.topics.at(-1) } });
    }
    return route.fulfill({ json: { ok: true, topics: { items: state.topics.filter((row) => row.status !== "dismissed"), question_count: 12 } } });
  });
  await page.route("**/v1/topics/suggest", (route) => {
    state.topics.push(
      { id: "s1", name: "Boat folding", status: "suggested", questions: ["How do boats fold?", "Which fold floats best?"], created_at: date, updated_at: date },
      { id: "s2", name: "Glue choice", status: "suggested", questions: ["Which glue is best?"], created_at: date, updated_at: date },
    );
    return route.fulfill({ json: { ok: true, topics: { items: state.topics, question_count: 12 } } });
  });
  const show = () => {
    const topics = state.topics.filter((row) => row.status === "approved");
    return {
      show_id: showId, name: "Paper Radio",
      topics: topics.map((row, index) => ({
        id: row.id, name: row.name,
        clips: state.matched && index === 0 ? [1, 2, 3, 4, 5, 6, 7].map((n) => clip(n, "It compares folds that stay afloat.")) : [],
      })),
      other_clips: [clip(9, null)],
      hidden_clips: [] as object[],
      unchecked_count: topics.length && !state.matched ? 1 : 0,
      episodes: [
        { source_id: "pod_sails", title: "Paper Sails", published_at: date, language: "en", summarized: false },
        { source_id: sourceId, title: "Paper Boat Workshop", published_at: date, language: "en", summarized: true },
      ],
    };
  };
  await page.route("**/v1/shows", (route) => route.fulfill({
    json: { ok: true, shows: [{ show_id: showId, name: "Paper Radio", episode_count: 2, summarized_count: 1 }] },
  }));
  await page.route(`**/v1/shows/${showId}`, (route) => route.fulfill({ json: { ok: true, show: show() } }));
  await page.route(`**/v1/shows/${showId}/match`, (route) => {
    if (state.failMatch) {
      state.failMatch = false;
      return route.fulfill({ status: 502, json: { ok: false, error: { code: "TOPIC_GENERATION_FAILED", message: "The model returned an unusable reply. Try again." } } });
    }
    state.matched = true;
    return route.fulfill({ json: { ok: true, show: show() } });
  });
  return state;
}

test("topics count only once followed, and then shape the show's page", async ({ page }) => {
  const state = await mockShows(page);
  await page.goto("/index.html#/whats-new");
  await page.getByRole("link", { name: "Open show pages" }).click();
  await expect(page.locator(".appbar-nav").getByRole("button", { name: "What's new" })).toHaveAttribute("aria-current", "page");

  const topics = page.getByRole("region", { name: "Your topics" });
  await expect(topics).toContainText("sends your 12 most recent questions and the names of topics you follow");
  await topics.getByRole("button", { name: "Suggest topics" }).click();
  await expect(topics).toContainText("You asked: “How do boats fold?”, “Which fold floats best?”");
  await expect(topics).toContainText("You don't follow any topics yet.");

  await page.getByRole("link", { name: "Open Paper Radio" }).click();
  const show = page.getByRole("region", { name: "Paper Radio" });
  await expect(show).toContainText("1 of 2 episodes summarized");
  await expect(show.getByRole("heading", { name: "Highlights" })).toBeVisible();
  await expect(show.getByRole("button", { name: "Find clips for my topics" })).toHaveCount(0);

  await topics.getByRole("button", { name: "Edit Boat folding" }).click();
  await topics.getByLabel("Topic name").fill("Folding boats");
  await topics.getByRole("button", { name: "Save and follow" }).click();
  await topics.getByRole("button", { name: "Dismiss Glue choice" }).click();
  await expect(topics).not.toContainText("You asked");
  await expect(topics.getByRole("heading", { name: "Your topics" })).toBeFocused();
  expect(state.bodies).toEqual([
    { id: "s1", name: "Folding boats", status: "approved" }, { id: "s2", status: "dismissed" },
  ]);

  state.failMatch = true;
  await show.getByRole("button", { name: "Find clips for my topics" }).click();
  await expect(show.getByRole("alert")).toContainText("Could not update this show.");
  await expect(show.getByRole("alert")).toContainText("unusable reply");
  await show.getByRole("button", { name: "Find clips for my topics" }).click();
  await expect(show.getByRole("heading", { name: "Folding boats" })).toBeVisible();
  await expect(show.getByText("Why it's here: It compares folds")).toHaveCount(5);
  await expect(show.locator("img")).toHaveCount(0);
  await show.getByRole("button", { name: "Show 2 more for Folding boats" }).click();
  await expect(show.getByText("Why it's here: It compares folds")).toHaveCount(7);
  await expect(show.getByRole("alert")).toHaveCount(0);

  const again = page.waitForRequest(`**/v1/shows/${showId}/match`);
  await show.getByRole("button", { name: "Check all clips again" }).click();
  expect((await again).postDataJSON().recheck).toBe(true);
});

test("plays a clip and summarizes a waiting episode", async ({ page }) => {
  await mockShows(page);
  await page.goto(`/index.html#/shows/${showId}`);
  const show = page.getByRole("region", { name: "Paper Radio" });
  await show.getByRole("button", { name: /9:00/ }).click();
  await expect(show.locator("audio, video")).toBeVisible();

  await show.getByRole("button", { name: "Summarize: Paper Sails" }).click();
  await expect(show.getByRole("button", { name: "Summarize: Paper Sails" })).toHaveCount(0);

  await page.getByRole("button", { name: "All shows" }).click();
  await expect(page.getByRole("heading", { name: "Choose a show" })).toBeVisible();
  await page.getByLabel("Add a topic").fill("Paper sails");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await expect(page.getByRole("button", { name: "Remove Paper sails" })).toBeVisible();
});

test("votes keep a clip, hide it and bring it back", async ({ page }) => {
  await mockShows(page);
  const base = { show_id: showId, name: "Paper Radio", topics: [], unchecked_count: 0, episodes: [] };
  const bodies: { claim_id: string; rating: string | null }[] = [];
  let fail = false;
  let ratings: Record<string, string | null> = {};
  const show = () => {
    const clips = [1, 2].map((n) => ({ ...clip(n, null), rating: ratings[`claim_${n}`] ?? null }));
    return {
      ...base, other_clips: clips.filter((row) => row.rating !== "down"),
      hidden_clips: clips.filter((row) => row.rating === "down"),
    };
  };
  await page.route(`**/v1/shows/${showId}`, (route) => route.fulfill({ json: { ok: true, show: show() } }));
  await page.route(`**/v1/shows/${showId}/votes`, (route) => {
    if (fail) return route.fulfill({ status: 400, json: { ok: false, error: { code: "INVALID_INPUT", message: "This clip is no longer on the page." } } });
    const body = route.request().postDataJSON();
    bodies.push(body);
    ratings = { ...ratings, [body.claim_id]: body.rating };
    return route.fulfill({ json: { ok: true, show: show() } });
  });
  await page.goto(`/index.html#/shows/${showId}`);
  const keep = page.getByRole("button", { name: /^Keep at the top: Point 1/ });
  await keep.click();
  await expect(keep).toHaveAttribute("aria-pressed", "true");
  await expect(keep).toBeFocused();
  await page.getByRole("button", { name: /^Hide: Point 2/ }).click();
  await expect(page.getByRole("button", { name: /^Hide: Point 2/ })).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Paper Radio" })).toBeFocused();
  await page.getByText("Hidden by your votes (1)").click();
  await page.getByRole("button", { name: /^Undo 👎: Point 2/ }).click();
  await expect(page.getByRole("button", { name: /^Hide: Point 2/ })).toBeVisible();
  await keep.click();
  await expect(keep).toHaveAttribute("aria-pressed", "false");
  expect(bodies.map(({ claim_id, rating }) => [claim_id, rating])).toEqual([
    ["claim_1", "up"], ["claim_2", "down"], ["claim_2", null], ["claim_1", null],
  ]);
  fail = true;
  await keep.click();
  await expect(page.getByRole("alert")).toContainText("no longer on the page");
});

test("votes under topics move a clip, undo one by one and outlast older page loads", async ({ page }) => {
  const state = await mockShows(page);
  const topics = [{ id: "t0", name: "Folding" }, { id: "t1", name: "Glue" }];
  const bodies: object[] = [];
  let disliked: string[] = [];
  let general: string | null = "up";
  const show = () => {
    const home = topics.find((topic) => !disliked.includes(topic.id));
    return {
      show_id: showId, name: "Paper Radio", unchecked_count: 0, episodes: [], other_clips: [],
      topics: topics.map((topic) => ({ ...topic, clips: topic === home ? [{ ...clip(1, "It fits."), rating: general }] : [] })),
      hidden_clips: disliked.map((id) => ({ ...clip(1, null), rating: "down", vote_topic_id: id })),
    };
  };
  let hold: Promise<void> | null = null;
  let loads = 0;
  await page.route(`**/v1/shows/${showId}`, async (route) => {
    loads += 1;
    const json = { ok: true, show: show() };
    await hold;
    await route.fulfill({ json });
  });
  await page.route(`**/v1/shows/${showId}/votes`, async (route) => {
    const { topic_id, rating } = route.request().postDataJSON();
    bodies.push({ topic_id, rating });
    if (topic_id === null) general = rating;
    else disliked = rating === "down" ? [...disliked, topic_id] : disliked.filter((id) => id !== topic_id);
    await route.fulfill({ json: { ok: true, show: show() } });
  });
  await page.goto(`/index.html#/shows/${showId}`);
  const region = page.getByRole("region", { name: "Paper Radio" });
  const status = region.getByRole("status");
  // A like from outside topics is cleared outside topics.
  await region.getByRole("button", { name: /^Keep at the top/ }).click();
  await expect(status).toHaveText("Vote removed.");

  // Start a page load that is answered only after the next vote.
  let release = () => {};
  hold = new Promise<void>((resolve) => { release = resolve; });
  const before = loads;
  state.topics.push({ id: "t0", name: "Folding", status: "approved", questions: [], created_at: date, updated_at: date });
  await page.getByLabel("Add a topic").fill("Sails");
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await expect.poll(() => loads).toBe(before + 1);
  await region.getByRole("button", { name: /^Hide/ }).click();
  await expect(status).toHaveText("Moved to Glue. You can undo this under Hidden by your votes.");
  hold = null;
  release();
  await expect.poll(() => loads).toBe(before + 2);
  await expect(region.getByText("Hidden by your votes (1)")).toBeVisible();

  await region.getByRole("button", { name: /^Hide/ }).click();
  await expect(status).toHaveText("Hidden. You can undo this under Hidden by your votes.");
  await region.getByText("Hidden by your votes (2)").click();
  await region.getByRole("button", { name: /^Undo 👎 for Glue/ }).click();
  await expect(region.getByRole("button", { name: /^Undo 👎/ })).toHaveCount(1);
  expect(bodies).toEqual([
    { topic_id: null, rating: null }, { topic_id: "t0", rating: "down" },
    { topic_id: "t1", rating: "down" }, { topic_id: "t1", rating: null },
  ]);
});

test("a slow vote leaves the focus where the reader moved it", async ({ page }) => {
  await mockShows(page);
  let finish = () => {};
  const waiting = new Promise<void>((resolve) => { finish = resolve; });
  await page.route(`**/v1/shows/${showId}/votes`, async (route) => {
    await waiting;
    await route.fulfill({ status: 400, json: { ok: false, error: { code: "INVALID_INPUT", message: "Try again." } } });
  });
  await page.goto(`/index.html#/shows/${showId}`);
  await page.getByRole("button", { name: /^Hide: Point 9/ }).click();
  await page.getByLabel("Add a topic").fill("Sails");
  finish();
  await expect(page.getByRole("alert")).toContainText("Try again.");
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  await expect(page.getByLabel("Add a topic")).toBeFocused();
});

test("keeps finding clips while another page is open", async ({ page }) => {
  const state = await mockShows(page);
  state.topics.push({ id: "t0", name: "Folding boats", status: "approved", questions: [], created_at: date, updated_at: date });
  let finish = () => {};
  const waiting = new Promise<void>((resolve) => { finish = resolve; });
  await page.route(`**/v1/shows/${showId}/match`, async (route) => { await waiting; await route.fallback(); });
  await page.goto(`/index.html#/shows/${showId}`);
  await page.getByRole("button", { name: "Find clips for my topics" }).click();
  await page.locator(".appbar-nav").getByRole("button", { name: "Settings" }).click();
  await expect(page.getByRole("heading", { name: "Shows", exact: true })).toHaveCount(0);
  await page.goBack();
  await expect(page.getByRole("button", { name: "Finding clips…" })).toBeDisabled();
  finish();
  await expect(page.getByText("Why it's here: It compares folds")).toHaveCount(5);
});

test("recovers from a failed progress check and a damaged address", async ({ page }) => {
  const state = await mockShows(page);
  let status = "running";
  await page.route("**/v1/release-summaries", (route) => {
    if (status === "error") return route.fulfill({ status: 500, json: { ok: false, error: { code: "INTERNAL_ERROR", message: "Busy" } } });
    return route.fulfill({ json: { ok: true, summaries: [{ source_id: "pod_sails", status, title: "Paper Sails", published_at: date, error: { message: "No sails." } }] } });
  });
  await page.goto(`/index.html#/shows/${showId}`);
  await expect(page.getByRole("button", { name: "Find clips for my topics" })).toHaveCount(0);
  await expect(page.getByText(/In progress|Summarizing|Running/)).toBeVisible();
  status = "error";
  await expect(page.getByText("Could not check summary progress.")).toBeVisible();
  status = "failed";
  await expect(page.getByRole("button", { name: "Try again: Paper Sails" })).toBeVisible();
  await expect(page.getByText("Could not check summary progress.")).toHaveCount(0);

  await page.getByRole("button", { name: "Suggest topics" }).click();
  await page.getByRole("button", { name: "Edit Glue choice" }).click();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("button", { name: "Edit Glue choice" })).toBeFocused();
  expect(state.bodies).toEqual([]);

  await page.goto("/index.html#/shows/%");
  await expect(page.getByRole("heading", { name: "Choose a show" })).toBeVisible();
});

test("tells YouTube only the app's address, so that clips play", async ({ page }) => {
  await mockShows(page);
  // The app serves its pages with this header, unlike the test server.
  await page.route("**/index.html", async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, headers: { ...response.headers(), "referrer-policy": "no-referrer" } });
  });
  await page.route(`**/v1/shows/${showId}`, (route) => route.fulfill({
    json: { ok: true, show: {
      show_id: showId, name: "Paper Radio", topics: [], unchecked_count: 0, episodes: [], hidden_clips: [],
      other_clips: [{ ...clip(9, null), source_id: "abcdef12345" }],
    } },
  }));
  const embed = page.waitForRequest("https://www.youtube.com/embed/**");
  const response = await page.goto(`/index.html#/shows/${showId}`);
  expect(response.headers()["referrer-policy"]).toBe("no-referrer");
  await page.getByRole("button", { name: /9:00/ }).click();
  expect((await (await embed).allHeaders()).referer).toBe(`${new URL(page.url()).origin}/`);
});

test("fits a phone screen", async ({ page }) => {
  const state = await mockShows(page);
  state.matched = true;
  state.topics.push({ id: "t0", name: "Folding boats", status: "approved", questions: [], created_at: date, updated_at: date });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/index.html#/shows/${showId}`);
  await expect(page.getByRole("heading", { name: "Folding boats" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
