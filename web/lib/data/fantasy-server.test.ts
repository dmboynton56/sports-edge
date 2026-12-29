import { expect, it, vi } from "vitest";

import { getFantasyFeed } from "@/lib/data/fantasy-server";

vi.mock("@/lib/data/supabase", () => ({
  getSupabaseMissingEnv: () => [],
  supabaseRest: async () => null,
}));

vi.mock("fs", () => ({
  promises: {
    readFile: async () => JSON.stringify({
      projections: [{ player_id: "p1", team: "DEN", points: 200 }],
      weekly: {
        1: [{ player_id: "p1", points: 10 }],
        2: [{ player_id: "p1", points: 23 }],
      },
    }),
  },
}));

it("expands only the requested week and inherits preseason player context", async () => {
  const preseason = await getFantasyFeed("preseason");
  expect(preseason.weekly).toEqual({});
  expect(preseason.projections[0].points).toBe(200);

  const week = await getFantasyFeed("week", 2);
  expect(Object.keys(week.weekly)).toEqual(["2"]);
  expect(week.projections).toMatchObject([{ player_id: "p1", team: "DEN", points: 23 }]);
});

it("leaves missing weeks empty even when preseason projections exist", async () => {
  const feed = await getFantasyFeed("week", 3);
  expect(feed.dataSource).toBe("static_json");
  expect(feed.projections).toEqual([]);
});
