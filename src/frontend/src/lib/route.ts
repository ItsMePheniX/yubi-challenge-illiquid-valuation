import { useEffect, useState } from "react";

/** Hash routes keep the app a static bundle: the server never sees client-side paths. */
export type Route =
  | { page: "monitor" }
  | { page: "bond"; bondId: string }
  | { page: "workbench" }
  | { page: "health" }
  | { page: "curve" }
  | { page: "runs" };

export function parseHash(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const head = parts[0];
  switch (head) {
    case "bond":
      return parts[1] ? { page: "bond", bondId: decodeURIComponent(parts[1]) } : { page: "monitor" };
    case "workbench":
    case "health":
    case "curve":
    case "runs":
      return { page: head };
    default:
      return { page: "monitor" };
  }
}

export function hrefFor(route: Route): string {
  if (route.page === "bond") return `#/bond/${encodeURIComponent(route.bondId)}`;
  return route.page === "monitor" ? "#/" : `#/${route.page}`;
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseHash(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}
