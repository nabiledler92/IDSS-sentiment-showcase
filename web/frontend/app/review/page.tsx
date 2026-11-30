import type { Metadata } from "next";
import { pageMeta } from "@/lib/seo";
import { ReviewForm } from "./ReviewForm";

export const metadata: Metadata = pageMeta({
  path: "/review",
  title: "Analyze a review | Kopi Sentiment IDSS",
  description:
    "Paste one kopi F&B customer review, in Malay, English or a mix, and see whether it is Negative, Neutral or Positive, with a recommended action for the team.",
  image: "review.png",
  imageAlt: "Kopi Sentiment IDSS: analyze a single customer review",
});

export default function ReviewPage() {
  return (
    <>
      <h2>Analyze a single review</h2>
      <ReviewForm />
    </>
  );
}
