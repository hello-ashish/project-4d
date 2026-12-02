import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FOURTH — Interactive 4D Video Explorer",
  description: "Explore video and geometry beyond three dimensions.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
