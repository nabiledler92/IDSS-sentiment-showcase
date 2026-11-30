import type { Metadata } from "next";
import { HOME_DESCRIPTION } from "@/lib/home";
import { SITE_NAME, SITE_URL, pageMeta } from "@/lib/seo";
import { BatchAnalyze } from "./BatchAnalyze";

export const metadata: Metadata = pageMeta({
  path: "/",
  title: "Kopi Sentiment IDSS | Nabil Takiyuddin",
  description: HOME_DESCRIPTION,
  image: "home.png",
  imageAlt: "Kopi Sentiment IDSS: batch analysis of customer reviews with an AI insights brief",
});

// Structured data: a free web app, authored by Nabil Takiyuddin.
const appLd = {
  "@context": "https://schema.org",
  "@type": "WebApplication",
  name: SITE_NAME,
  url: SITE_URL,
  description: HOME_DESCRIPTION,
  applicationCategory: "BusinessApplication",
  operatingSystem: "Web",
  inLanguage: "en",
  isAccessibleForFree: true,
  offers: { "@type": "Offer", price: "0", priceCurrency: "MYR" },
  author: { "@type": "Person", name: "Nabil Takiyuddin", url: "https://nabil-takiyuddin.dev" },
  isBasedOn: "https://nabil-takiyuddin.dev/projects/kopi-sentiment-idss",
};

export default function BatchPage() {
  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(appLd).replace(/</g, "\\u003c") }}
      />
      <h2>Batch analyze a file of reviews</h2>
      <BatchAnalyze />
    </>
  );
}
