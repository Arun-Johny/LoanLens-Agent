import { query, mutation } from "./_generated/server";
import { v } from "convex/values";

// Save underwriting evaluation result
export const saveEvaluation = mutation({
  args: {
    loanId: v.string(),
    riskScore: v.number(),
    riskLevel: v.string(),
    humanReviewRequired: v.boolean(),
    findings: v.array(v.string()),
    verifications: v.any(),
    aiSummary: v.union(v.string(), v.null()),
    summary: v.union(v.string(), v.null()),
    mlProbability: v.union(v.number(), v.null()),
  },
  handler: async (ctx, args) => {
    const timestamp = new Date().toISOString();
    const existing = await ctx.db
      .query("underwriting_evaluations")
      .withIndex("by_loanId", (q) => q.eq("loanId", args.loanId))
      .first();

    if (existing) {
      await ctx.db.patch(existing._id, {
        riskScore: args.riskScore,
        riskLevel: args.riskLevel,
        humanReviewRequired: args.humanReviewRequired,
        findings: args.findings,
        verifications: args.verifications,
        aiSummary: args.aiSummary,
        summary: args.summary,
        mlProbability: args.mlProbability,
        timestamp: timestamp,
      });
      return existing._id;
    }

    return await ctx.db.insert("underwriting_evaluations", {
      ...args,
      timestamp: timestamp,
    });
  },
});

// Get evaluation for a loan
export const getEvaluation = query({
  args: { loanId: v.string() },
  handler: async (ctx, args) => {
    return await ctx.db
      .query("underwriting_evaluations")
      .withIndex("by_loanId", (q) => q.eq("loanId", args.loanId))
      .first();
  },
});

// Save document record claims
export const saveDocumentRecord = mutation({
  args: {
    loanId: v.string(),
    docType: v.string(),
    claims: v.any(),
  },
  handler: async (ctx, args) => {
    const timestamp = new Date().toISOString();
    return await ctx.db.insert("document_records", {
      loanId: args.loanId,
      docType: args.docType,
      claims: args.claims,
      uploadedAt: timestamp,
    });
  },
});

// List document records for a loan
export const listDocumentsForLoan = query({
  args: { loanId: v.string() },
  handler: async (ctx, args) => {
    return await ctx.db
      .query("document_records")
      .withIndex("by_loanId", (q) => q.eq("loanId", args.loanId))
      .collect();
  },
});
