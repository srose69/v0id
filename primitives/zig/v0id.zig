//! Public surface of the Zig primitives; a generated main.zig imports only this file.
//! base.zig vector math | par.zig thread pool | gemm.zig formats + row dots | norm.zig norms, mHC, residuals |
//! attention.zig | moe.zig SwiMGLU + FFN | ple.zig | head.zig

pub const kMaxT = @import("base.zig").kMaxT;
pub const allocF32 = @import("base.zig").allocF32;
pub const gpa = @import("base.zig").gpa;
pub const Pool = @import("par.zig").Pool;
pub const Par = @import("par.zig").Par;
pub const Fmt = @import("gemm.zig").Fmt;
pub const Mat = @import("gemm.zig").Mat;
pub const gemmRows = @import("gemm.zig").gemmRows;
pub const pgemm = @import("gemm.zig").pgemm;
pub const gatherRow = @import("gemm.zig").gatherRow;
pub const MhcW = @import("norm.zig").MhcW;
pub const rmsnormRows = @import("norm.zig").rmsnormRows;
pub const mhcMaps = @import("norm.zig").mhcMaps;
pub const mhcMix = @import("norm.zig").mhcMix;
pub const mhcMerge = @import("norm.zig").mhcMerge;
pub const plainMerge = @import("norm.zig").plainMerge;
pub const gateMerge = @import("norm.zig").gateMerge;
pub const addInto = @import("norm.zig").addInto;
pub const attnProject = @import("attention.zig").attnProject;
pub const attnCache = @import("attention.zig").attnCache;
pub const attnCore = @import("attention.zig").attnCore;
pub const Experts = @import("moe.zig").Experts;
pub const FfnLists = @import("moe.zig").FfnLists;
pub const ffnRoute = @import("moe.zig").ffnRoute;
pub const ffnExperts = @import("moe.zig").ffnExperts;
pub const pleInputs = @import("ple.zig").pleInputs;
pub const pleRead = @import("ple.zig").pleRead;
pub const headVector = @import("head.zig").headVector;
