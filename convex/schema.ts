import { defineSchema, defineTable } from "convex/server";
import { v } from "convex/values";

export default defineSchema({
  loans: defineTable({
    loanId: v.string(),
    clientName: v.string(),
    status: v.string(), // PENDING, APPROVED, REJECTED, HUMAN_REVIEW
    cibilScore: v.number(),
    loanAmount: v.number(),
    loanTerm: v.number(),
    incomeAnnum: v.number(),
    bankAssetValue: v.number(),
    presetFolder: v.union(v.string(), v.null()),
    createdAt: v.string(),
  })
    .index("by_loanId", ["loanId"])
    .index("by_status", ["status"]),

  underwriting_evaluations: defineTable({
    loanId: v.string(),
    riskScore: v.number(),
    riskLevel: v.string(),
    humanReviewRequired: v.boolean(),
    findings: v.array(v.string()),
    verifications: v.any(), // JSON object of verification outputs
    aiSummary: v.union(v.string(), v.null()),
    summary: v.union(v.string(), v.null()),
    mlProbability: v.union(v.number(), v.null()),
    timestamp: v.string(),
  }).index("by_loanId", ["loanId"]),

  document_records: defineTable({
    loanId: v.string(),
    docType: v.string(),
    claims: v.any(), // JSON extracted claims
    uploadedAt: v.string(),
  }).index("by_loanId", ["loanId"]),

  audit_logs: defineTable({
    loanId: v.string(),
    action: v.string(),
    actor: v.string(),
    details: v.any(),
    timestamp: v.string(),
  }).index("by_loanId", ["loanId"]),
});
