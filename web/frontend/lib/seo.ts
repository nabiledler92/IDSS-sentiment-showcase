import type { Metadata } from "next";

export const SITE_URL = "https://idss.nabil-takiyuddin.dev";
export const SITE_NAME = "Kopi Sentiment IDSS";
/** Last time page content changed (YYYY-MM-DD); used as the sitemap lastmod. */
export const CONTENT_UPDATED = "2026-12-01";

type PageMeta = {
  /** Path from the site root, e.g. "/review". */
  path: string;
  /** Full title for search results and share cards. */
  title: string;
  description: string;
  /** File in public/og/ (1200×630 screenshot of the page). */
  image: string;
  imageAlt: string;
};

/**
 * Per-page metadata with canonical URL, Open Graph and X card. A page that sets
 * openGraph replaces the layout's whole openGraph object, so every page builds
 * the full set here rather than relying on inheritance.
 */
export function pageMeta({ path, title, description, image, imageAlt }: PageMeta): Metadata {
  const images = [{ url: `/og/${image}`, width: 1200, height: 630, alt: imageAlt, type: "image/png" }];
  return {
    title: { absolute: title },
    description,
    alternates: { canonical: path },
    openGraph: { type: "website", siteName: SITE_NAME, locale: "en_MY", url: path, title, description, images },
    twitter: { card: "summary_large_image", title, description, images },
  };
}
