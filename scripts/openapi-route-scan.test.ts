import { expect, test } from "bun:test";
import { scanMountedRoutes } from "./openapi-route-scan";

test("scanMountedRoutes resolves const mounts and flags the rest", () => {
  const consts = new Map([["MESH_REROUTE_PATH", "/v1/mesh/reroute"]]);
  const { mounted, unresolved } = scanMountedRoutes(
    [
      "Router::with_path(\"/v1/models\")",
      "Router::with_path(crate::routes::mesh::MESH_REROUTE_PATH)\n    .post(handler)",
      "Router::with_path(SOMETHING_ELSE)",
    ],
    consts,
  );
  expect(mounted).toEqual(["/v1/models", "/v1/mesh/reroute"]);
  expect(unresolved).toEqual(["SOMETHING_ELSE"]);
});
