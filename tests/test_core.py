"""Aggregated fast regression tests (split into cohesive modules)."""

from tests._core_support import *

from _core_CoreModelTests import CoreModelTests
from _core_CostModelTests import CostModelTests
from _core_StatisticsTests import StatisticsTests
from _core_StatisticsTests import ResultsAnalysisDiagnosticsTests
from _core_DesignPreparationTests_00 import DesignPreparationTests
from _core_DesignPreparationTests_01 import DesignPreparationTestsPart2
from _core_DesignPreparationTests_02 import DesignPreparationTestsPart3
from _core_DesignPreparationTests_03 import DesignPreparationTestsPart4
from _core_DesignPreparationTests_04 import DesignPreparationTestsPart5
from _core_DesignPreparationTests_05 import DesignPreparationTestsPart6
from _core_DesignPreparationTests_06 import DesignPreparationTestsPart7
from _core_DesignPreparationTests_base import _DesignPreparationTestsBase
from _core_DesignPreflightTests import DesignPreflightTests
from _core_DesignToolsTests import (
    DeviceAllocationTests,
    DeviceAllocationVerifyTests,
    PreregistrationRegistryStampTests,
    PreregistrationRegistryVerifyTests,
)
from _core_ReplicationLadderTests import (
    ReplicationLadderConfirmatoryTests,
    ReplicationLadderPilotAndInputTests,
    ReplicationLadderReplicationTests,
)
from _core_DataDriftTests import DataDriftCompareTests, DataDriftMonitorTests
from _core_RoutingTests import RoutingTests
from _core_ReproducibilityTests import ReproducibilityTests
from _core_ReviewFixDocumentMaskTests import ReviewFixDocumentMaskTests
from _core_ReviewFixRoutingTests import ReviewFixRoutingTests
from _core_ReviewFixScalerTests import ReviewFixScalerTests
from _core_RunAuditTests import RunAuditTests
from _core_NearDuplicateDataTests import NearDuplicateDataTests
from _core_DataPlanTests import DataPlanTests
from _core_DataMethodologyTests import DataMethodologyTests
from _core_DataMethodologyWiringTests import DataMethodologyWiringTests
from _core_DataProcessingWiringTests import (
    DataCardWiringTests,
    DataLineageWiringTests,
    DataManifestTests,
    DomainManifestWiringTests,
    ProgressiveCleaningWorkflowTests,
    ResplitSensitivityTests,
)
from _core_DataQualityScorecardTests import (
    DataQualityScorecardIntegrationTests,
    DataQualityScorecardUnitTests,
)
from _core_DocWeightingTests import DocWeightingTests, TestLedgerEnvironmentTests
from _core_DockerEnvironmentTests import DockerEnvironmentTests, DockerGpuEntrypointTests
from _core_ProcessTests import ProcessTests
from _core_PreregistrationTests import PreregistrationCoverageTests, PreregistrationTests
from _core_AnalysisImprovementTests import (
    MetaAnalysisTests,
    CompareMetaAnalysisIntegrationTests,
    EggerRegressionTests,
)
from _core_AnalysisPlanCoverageTests import (
    AnalysisPlanCoverageTests,
    BlindingRoundTripTests,
    CliWiringTests,
    MetaAnalysisExtensionTests,
    NegativeControlTests,
    ReportIntegrationTests,
    SequentialAnalysisTests,
)
from _core_MethodologyExtensionTests import (
    CoverageDimensionTests,
    CurvePhenotypeTests,
    EffectCalibrationTests,
    MethodologyCliWiringTests,
    MethodologyReportIntegrationTests,
)
from _core_MultiverseAnalysisTests import (
    MultiverseCliWiringTests,
    MultiverseCoverageDimensionTests,
    MultiverseEstimatorTests,
    MultiverseOptionTests,
    MultiverseReportIntegrationTests,
    MultiverseVerdictTests,
)
from _core_SeedStabilityTests import (
    BootstrapAdequacyTests,
    SeedStabilityCliWiringTests,
    SeedStabilityCoverageDimensionTests,
    SeedStabilityOptionTests,
    SeedStabilityPredictionTests,
    SeedStabilityReportIntegrationTests,
    SeedStabilitySplitHalfTests,
    SeedStabilitySummaryTests,
)
from _core_BlindAnalysisTests import (
    ApplyBlindLabelsTests,
    BlindAnalysisPlanTests,
    BlindMappingLoadTests,
    BlindingStatusReportTests,
    UnblindAnalysisTests,
)
from _core_ResultAnalysisTests import (
    ComparisonAnalysisExtensionTests,
    CostEfficiencyTests,
    CrossMetricConsistencyTests,
    ExtrapolationRiskTests,
    HierarchicalMultiplicityTests,
    ParetoFrontierExtensionTests,
    ResultVerdictTests,
    RoutingSpecializationFdrTests,
    WindowSizeSensitivityTests,
)
from _core_CliDocsTests import CliDocsConsistencyTests, ConfigDocsConsistencyTests
from _core_SchemaTests import (
    ExampleConsistencyTests,
    SchemaCodeConsistencyTests,
    SchemaStructureTests,
)
from _core_StatisticalConstantsTests import StatisticalConstantsTests
from _core_ArtifactManifestTests import ArtifactManifestTests
from _core_EnvironmentSnapshotTests import EnvironmentSnapshotTests
from _core_EdgeCaseRegressionTests_00 import EdgeCaseRegressionTests
from _core_EdgeCaseRegressionTests_01 import EdgeCaseRegressionTestsPart2
from _core_NumericalScaleTests import NumericalScaleTests
from _core_CurveMeanMetricTests import CurveMeanMetricTests
from _core_GroupClusterRegressionTests import GroupClusterRegressionTests
from _core_CleaningAblationTests import (
    CleaningAblationAnalysisTests,
    CleaningAblationArmTests,
    CleaningAblationCliErrorTests,
    CleaningAblationCliWiringTests,
    CleaningAblationFactorKeysTests,
    CleaningAblationPlanTests,
    CleaningDeletionRecordTests,
    HolmAdjustTests,
    StripSweepArgsExtraFlagsTests,
)
from _core_EvaluationDesignTests import (
    EvaluationDesignCliWiringTests,
    EvaluationDesignPlannerTests,
    EvaluationDesignPreregistrationCheckTests,
    EvaluationDesignRealizedAuditTests,
    EvaluationDesignSchemaTests,
)
from _core_TimeToQualityTests import (
    TimeToQualityAggregateIntegrationTests,
    TimeToQualityCliWiringTests,
    TimeToQualityCoverageDimensionTests,
    TimeToQualityFirstPassageTests,
    TimeToQualityOptionTests,
    TimeToQualityPairStatisticsTests,
    TimeToQualityPreregistrationTests,
    TimeToQualityRunAnalysisTests,
    TimeToQualityUnigramRelativeTests,
)
from _core_MethodologyUpgradeTests import (
    ExactSequentialBoundaryTests,
    RestrictedPermutationTests,
    RemlMetaAnalysisTests,
)
from _core_NegativeControlTests import (
    InputShufflingControlTests,
    NegativeControlsIntegrationTests,
    ZeroWeightControlTests,
)
from _core_ParetoTests import ParetoFrontierTests
from _core_SobolSensitivityTests import (
    SobolFormatTests,
    SobolIndicesTests,
    SobolOptionsTests,
)
from _core_SelectionInflationTests import (
    SelectionInflationCoverageDimensionTests,
    SelectionInflationOptionTests,
    SelectionInflationStatisticsTests,
    SelectionInflationSummaryTests,
    SelectionPlotScriptTests,
    SelectionPosthocScriptTests,
)
from _core_BcaBootstrapTests import (
    BcaBootstrapIntervalTests,
    BcaContrastSensitivityTests,
    BcaPosthocScriptTests,
    BcaZeroCrossingVerdictTests,
)
from _core_RunInfluenceTests import (
    RobustLocationEstimatorTests,
    RunInfluenceContrastTests,
    RunInfluencePosthocScriptTests,
    RunInfluenceProfileTests,
    RunInfluenceReportTests,
)
from _core_ReproPackageTests import ReproPackageTests
from _core_ResearchLedgerTests import (
    DesignHistoryLedgerTests,
    PeekLedgerTests,
    SeedSetGuardTests,
)
from _core_ReviewFixStatsTests import ReviewFixStatsTests
from _core_BugFixRegressionTests import (
    BcaAccelerationSignTests,
    BinomUpperBoundTests,
    BootstrapEndpointTests,
    CleaningImpactTests,
    CliffsDeltaBoolTests,
    ConfigOverflowTests,
    CrossDatasetEvidenceTests,
    CurvePhenotypeCategoryTests,
    DesignReadinessPowerAdviceTests,
    EntityManifestCoverageTests,
    EvaluationWindowThresholdTests,
    MarginSensitivityNegativeSeTests,
    MultiMetricDirectionTests,
    MultiScaleAblationTests,
    ParetoAnalysisTests,
    PreregistrationCorruptProtocolTests,
    ReproPackageDuplicateNameTests,
    RoutingSetBoolTests,
    RunOrderCorruptSeedTests,
    SeedStabilityMinSeedsTests,
    SensitivityRobustnessTests,
    SubpopulationIndexTests,
    SwiGLUMixedFreezeTests,
    TrajectoryEffectTests,
)
from _core_ReviewFixCompareTests import ReviewFixCompareTests
from _core_LoopDepthAblationTests import LoopDepthAblationTests
from _core_ReviewFixDataTests import ReviewFixDataTests
from _core_MainAuditRegressionTests import (
    AblationGapReportStatusTests,
    BudgetDesignEquivalenceReachabilityTests,
    CheckpointMemoryEstimateTests,
    CurveTableRatioColumnsTests,
    DataProvenancePreregistrationTests,
    DesignSimulationSummaryWarningTests,
    DesignSummaryPowerLineTests,
    EffectSizeQualityLabelTests,
    FamilyCorrectionDeclaredAlphaTests,
    FragilitySummaryBlockerTextTests,
    HierarchicalMetaUnitEstimatesTests,
    NearDuplicateContainmentRecallTests,
    NegativeControlsUnresolvedContrastTests,
    PowerAuditFewSeedsTests,
    ResumeMissingRngStateWarningTests,
    SequentialAnalysisClaimTests,
)
from _core_MainAuditDataFixTests import (
    DomainManifestNegativeIdTests,
    EffectiveDataWindowSourceTests,
    ProgressiveCleaningKindsTests,
    RecommendCleaningFlagTests,
    ResplitCutCandidatesTests,
)
from _core_MainAuditPreregFixTests import (
    CompareReportPreregistrationDetailTests,
    ConclusionCardModeTagTests,
    ConditionalMethodologyKeyTests,
    EquivalenceMarginPowerBlockTests,
    PilotSelectionMetricDefaultTests,
    ReadinessBudgetGateRecordTests,
    ReadinessRecommendationNumberingTests,
    ReproPackageResumeProvenanceTests,
    ResearchLedgerEdgeTests,
    SchemaOptionalNullTests,
    TrajectoryCliWiringTests,
)
from _core_AnalysisMethodologyTests import (
    PseudoreplicationDetectionTests,
    PowerPlanningTests,
    AblationGapReportTests,
)
from _core_AuditCompareTests import (
    AuditCompareTimeToQualityGuardrailTests,
    AuditCompareTimeToQualityHypothesisTests,
    AuditCompareTimeToQualityValidationTests,
)
from _core_AuditCoreTests import (
    AuditCorePaperCliAbbrevTests,
    AuditCoreRMSNormPrecisionTests,
)
from _core_AuditDataTests import (
    AuditDataDocWeightManifestWarningTests,
    AuditDataNearDupContainmentCandidateTests,
    AuditDataScorecardExactDuplicateTests,
    AuditDataSplitRepresentativenessExclusionTests,
)
from _core_AuditDesignTests import (
    AuditDesignBoundaryNullApplyTests,
    AuditDesignMemoryLoopDepthTests,
    AuditDesignReadinessSingleArmPowerTests,
    AuditDesignSummaryVarianceHintTests,
    AuditDesignWilliamsOddOrderTests,
)
from _core_AuditInfraTests import (
    AuditInfraCoverageRatchetTests,
    AuditInfraDesignSummaryTests,
    AuditInfraDeviceAllocationTests,
    AuditInfraPlotCompareTests,
    AuditInfraRegistryTests,
    AuditInfraReplicationLadderTests,
    AuditInfraSchemaGateTests,
    AuditInfraValidationScriptTests,
)
from _core_AuditStatsTests import (
    AuditStatsMetaAnalyzeInputTests,
    AuditStatsSequentialBoundaryTests,
)
from _core_FixA1Tests import (
    HierarchicalMetaWindowAcceptanceTests,
    PcurveZeroAndInvalidPTests,
    PowerPlanningSeedSdTests,
    SelectionInflationScaleInvarianceTests,
    SequentialUnhashableSeedTests,
    TimeToQualityIncomparableTargetTests,
)
from _core_FixA2Tests import (
    AuditProvenanceArgsTests,
    DataLineageEvalDependencyTests,
    DocWeightingEffectiveSupportTests,
    MixtureUnachievableTargetTests,
    ProgressiveCleaningAttributionTests,
    ResplitGroupCutCandidateTests,
    TrainTextIntegritySeparatorTests,
)
from _core_FixA3Tests import FixA3StatisticalBaselineLedgerTests
from _core_FixA4Tests import (
    FixA4BayesianSaturationTests,
    FixA4DesignPlanConsistencyTests,
    FixA4FamilyAdjustedIntervalTests,
    FixA4FragilityConsistencyTests,
    FixA4FragilitySummaryAlphaTests,
    FixA4HierarchicalFwerTests,
    FixA4MetaAnalyzeTests,
    FixA4ResultVerdictTests,
    FixA4SuiteFactorErrorTests,
)
from _core_FixA5Tests import (
    FixA5MetaSensitivityDocTests,
    FixA5PlotCompareInputHandlingTests,
    FixA5PreregistrationAdofNullTests,
    FixA5ThresholdValidationTests,
)
from _core_FixA6Tests import (
    FixA6AblationGapAllFailedTests,
    FixA6PreregistrationAbbrevTests,
    FixA6ReadinessOverBudgetTests,
    FixA6ReadinessParserWiringTests,
    FixA6RestrictedPermutationToleranceTests,
)
from _core_FixLeadTests import (
    FixLeadCliValidationTests,
    FixLeadCoercionOverflowTests,
    FixLeadMainflowAbbrevPreregistrationTests,
    FixLeadSequentialLooksTests,
    FixLeadTrajectoryAlphaTests,
)
from _core_Round2DataTests import (
    DocWeightOverflowTests,
    GroupHealthExcludedTests,
    ManifestGroupIdBoundsTests,
    MixtureEffectiveSupportTests,
    ProgressiveSnapshotAndStepTests,
)
from _core_Round2DesignTests import (
    AblationCoverageRound2Tests,
    AdofCoverageRound2Tests,
    DataProtocolAliasRound2Tests,
    DesignSummaryBudgetWarningRound2Tests,
    EquivalenceMarginDimensionRound2Tests,
    PowerPlanMarginFallbackRound2Tests,
    PreregistrationRecordRound2Tests,
    ReadinessBudgetRound2Tests,
)
from _core_Round2IntegrationTests import (
    DataProvenanceWiringTests,
    MetaAnalysisWiringTests,
    PseudoreplicationSplitTests,
    SequentialNormalizeTests,
    TrajectorySeedDiagnosticsTests,
)
from _core_Round2ModelTests import (
    ModelRound2CliModeConflictTests,
    ModelRound2CliOptionTests,
    ModelRound2MetricCategoryTests,
    ModelRound2RoutingGuardTests,
    ModelRound2ScalingLawTests,
)
from _core_Round2StatsTests import (
    BayesianFiniteSaturationTests,
    HierarchicalFwerInvalidPValueTests,
    PairedSignFlipCancellationTests,
    RestrictedPermutationTightToleranceTests,
    VerdictAlignmentTests,
)
from _core_Round2ToolingTests import (
    Round2CoverageRatchetTargetTests,
    Round2DocReferenceFenceTests,
    Round2EffectiveSeedsValidationTests,
    Round2JsonSchemasDocsTests,
    Round2PlotCompareTests,
    Round2PreregistrationBudgetMatchTests,
    Round2ReadmeCodemetaTests,
)
from _core_Round3CardSchemaTests import (
    Round3AblationGapFillCommonSeedTests,
    Round3BaselineAdequacyDeadBranchTests,
    Round3ConclusionCardAttritionTests,
    Round3CrossMetricZeroEffectTests,
    Round3PreregistrationSchemaConsistencyTests,
)
from _core_Round3CompareTests import (
    FamilyFingerprintRound3Tests,
    FamilyOverlapRound3Tests,
    MetaAnalysisDedupRound3Tests,
    WelchEquivalenceSeedCountRound3Tests,
)
from _core_Round3DataTests import (
    Round3GroupLengthCleaningTests,
    Round3GroupLengthIncludeTestTests,
    Round3NearDuplicateThresholdTests,
    Round3ResplitTestRegionTests,
    Round3ScorecardVerdictTests,
    Round3SummarizeEffectiveScriptTests,
)
from _core_Round3IntegrationTests import (
    EquivalenceMarginComparePipelineTests,
    EquivalenceMarginRecordingTests,
    ReadinessGateOrderingTests,
    TrajectoryCoverageTests,
    TrajectoryExclusionTests,
)
from _core_Round3ModelTests import (
    CrossDatasetComponentTests,
    EvaluationDesignAR1UnificationTests,
    ExtendedAblationPlanTests,
    RunnerHypothesisGateTests,
)
from _core_Round3StatsTests import (
    Round3StatsBcaStatisticTests,
    Round3StatsEggerTests,
    Round3StatsMetaEligibilityTests,
    Round3StatsSobolTests,
)
from _core_Round3ToolingTests import (
    AnalyzeSelectionMalformedTests,
    CompareDedupAndCoverageTests,
    DocAndLoopDepthConsistencyTests,
    EquivalenceMarginExplicitTests,
    ReadOnlyGuardPaperFlagTests,
    ReproPackageRound3Tests,
    ResumeBatchAndMarginEndToEndTests,
    SuiteAblationOptInTests,
    SweepArgAbbreviationTests,
)
from _core_Round4DataTests import (
    Round4ResplitAllDiscardedTests,
    Round4ScorecardTrainNearDuplicateTests,
    Round4TrainingTestSealingTests,
)
from _core_Round4DedupTests import (
    DownstreamDedupRound4Tests,
    PreregistrationResidualDriftRound4Tests,
    ReportUniqueContrastsRound4Tests,
)
from _core_Round4IntegrationTests import Round4StatisticalBaselineDataCardTests
from _core_Round4ModelTests import (
    EvalDesignRhoMinusOneTests,
    ExtendedAblationDisclosureTests,
    LoopDepthForwardingTests,
    ParetoR2Tests,
    ScalingCliWhitelistTests,
    WindowPredictionIntervalTests,
)
from _core_Round4PerfTests import (
    Round4PilotSizeRequiredSeedsTests,
    Round4PowerPlanPerformanceTests,
    Round4TostPowerFastPathTests,
)
from _core_Round4StatsTests import (
    Round4HierarchicalMultiplicityTests,
    Round4JointMetricAlphaTests,
    Round4PosthocDedupTests,
    Round4SobolTranslationTests,
)
from _core_Round4ToolingTests import (
    ExtensionDependencyTests,
    JsonSchemasDocTests,
    ReadOnlyEntryMutexTests,
    ReproduceScriptCommandTests,
)

import importlib
import inspect
import random
import sys

import numpy as np


class CoreTestCollectionTests(unittest.TestCase):
    def test_every_concrete_core_test_class_is_imported(self):
        aggregator = sys.modules[__name__]
        for path in sorted(Path(__file__).parent.glob("_core_*Tests.py")):
            module = importlib.import_module(path.stem)
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if obj.__module__ != module.__name__ or not issubclass(obj, unittest.TestCase):
                    continue
                has_tests = any(
                    callable(getattr(obj, attr, None))
                    for attr in dir(obj)
                    if attr.startswith("test_")
                )
                if not has_tests:
                    continue
                self.assertTrue(
                    hasattr(aggregator, name),
                    f"{path.name}:{name} 未汇入 tests/test_core.py",
                )
                self.assertIs(getattr(aggregator, name), obj)


# Reproducibility: Set random seeds

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
try:
    import torch

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
except ImportError:
    pass

if __name__ == "__main__":
    unittest.main()

__all__ = [
    "AblationCoverageRound2Tests",
    "AblationGapReportStatusTests",
    "AblationGapReportTests",
    "AdofCoverageRound2Tests",
    "AnalysisPlanCoverageTests",
    "AnalyzeSelectionMalformedTests",
    "ApplyBlindLabelsTests",
    "ArtifactManifestTests",
    "AuditCompareTimeToQualityGuardrailTests",
    "AuditCompareTimeToQualityHypothesisTests",
    "AuditCompareTimeToQualityValidationTests",
    "AuditCorePaperCliAbbrevTests",
    "AuditCoreRMSNormPrecisionTests",
    "AuditDataDocWeightManifestWarningTests",
    "AuditDataNearDupContainmentCandidateTests",
    "AuditDataScorecardExactDuplicateTests",
    "AuditDataSplitRepresentativenessExclusionTests",
    "AuditDesignBoundaryNullApplyTests",
    "AuditDesignMemoryLoopDepthTests",
    "AuditDesignReadinessSingleArmPowerTests",
    "AuditDesignSummaryVarianceHintTests",
    "AuditDesignWilliamsOddOrderTests",
    "AuditInfraCoverageRatchetTests",
    "AuditInfraDesignSummaryTests",
    "AuditInfraDeviceAllocationTests",
    "AuditInfraPlotCompareTests",
    "AuditInfraRegistryTests",
    "AuditInfraReplicationLadderTests",
    "AuditInfraSchemaGateTests",
    "AuditInfraValidationScriptTests",
    "AuditProvenanceArgsTests",
    "AuditStatsMetaAnalyzeInputTests",
    "AuditStatsSequentialBoundaryTests",
    "BayesianFiniteSaturationTests",
    "BcaAccelerationSignTests",
    "BcaBootstrapIntervalTests",
    "BcaContrastSensitivityTests",
    "BcaPosthocScriptTests",
    "BcaZeroCrossingVerdictTests",
    "BinomUpperBoundTests",
    "BlindAnalysisPlanTests",
    "BlindMappingLoadTests",
    "BlindingRoundTripTests",
    "BlindingStatusReportTests",
    "BootstrapEndpointTests",
    "BudgetDesignEquivalenceReachabilityTests",
    "CheckpointMemoryEstimateTests",
    "CleaningAblationAnalysisTests",
    "CleaningAblationArmTests",
    "CleaningAblationCliErrorTests",
    "CleaningAblationCliWiringTests",
    "CleaningAblationFactorKeysTests",
    "CleaningAblationPlanTests",
    "CleaningDeletionRecordTests",
    "CliDocsConsistencyTests",
    "CliWiringTests",
    "CliffsDeltaBoolTests",
    "CompareDedupAndCoverageTests",
    "CompareReportPreregistrationDetailTests",
    "ComparisonAnalysisExtensionTests",
    "ConclusionCardModeTagTests",
    "ConditionalMethodologyKeyTests",
    "ConfigDocsConsistencyTests",
    "ConfigOverflowTests",
    "CoreModelTests",
    "CoreTestCollectionTests",
    "CostEfficiencyTests",
    "CostModelTests",
    "CrossDatasetComponentTests",
    "CrossDatasetEvidenceTests",
    "CrossMetricConsistencyTests",
    "CurveMeanMetricTests",
    "CurvePhenotypeCategoryTests",
    "CurveTableRatioColumnsTests",
    "DataDriftCompareTests",
    "DataDriftMonitorTests",
    "DataLineageEvalDependencyTests",
    "DataMethodologyTests",
    "DataMethodologyWiringTests",
    "DataPlanTests",
    "DataProtocolAliasRound2Tests",
    "DataProvenancePreregistrationTests",
    "DataProvenanceWiringTests",
    "DataQualityScorecardIntegrationTests",
    "DataQualityScorecardUnitTests",
    "DesignHistoryLedgerTests",
    "DesignPreflightTests",
    "DesignPreparationTests",
    "DesignPreparationTestsPart2",
    "DesignPreparationTestsPart3",
    "DesignPreparationTestsPart5",
    "DesignPreparationTestsPart6",
    "DesignPreparationTestsPart7",
    "DesignReadinessPowerAdviceTests",
    "DesignSimulationSummaryWarningTests",
    "DesignSummaryBudgetWarningRound2Tests",
    "DesignSummaryPowerLineTests",
    "DeviceAllocationTests",
    "DeviceAllocationVerifyTests",
    "DocAndLoopDepthConsistencyTests",
    "DocWeightOverflowTests",
    "DocWeightingEffectiveSupportTests",
    "DocWeightingTests",
    "DockerEnvironmentTests",
    "DockerGpuEntrypointTests",
    "DomainManifestNegativeIdTests",
    "DownstreamDedupRound4Tests",
    "EdgeCaseRegressionTests",
    "EdgeCaseRegressionTestsPart2",
    "EffectSizeQualityLabelTests",
    "EffectiveDataWindowSourceTests",
    "EggerRegressionTests",
    "EntityManifestCoverageTests",
    "EnvironmentSnapshotTests",
    "EquivalenceMarginComparePipelineTests",
    "EquivalenceMarginDimensionRound2Tests",
    "EquivalenceMarginExplicitTests",
    "EquivalenceMarginPowerBlockTests",
    "EquivalenceMarginRecordingTests",
    "EvalDesignRhoMinusOneTests",
    "EvaluationDesignAR1UnificationTests",
    "EvaluationWindowThresholdTests",
    "ExampleConsistencyTests",
    "ExtendedAblationDisclosureTests",
    "ExtendedAblationPlanTests",
    "ExtensionDependencyTests",
    "ExtrapolationRiskTests",
    "FamilyCorrectionDeclaredAlphaTests",
    "FamilyFingerprintRound3Tests",
    "FamilyOverlapRound3Tests",
    "FixA3StatisticalBaselineLedgerTests",
    "FixA4BayesianSaturationTests",
    "FixA4DesignPlanConsistencyTests",
    "FixA4FamilyAdjustedIntervalTests",
    "FixA4FragilityConsistencyTests",
    "FixA4FragilitySummaryAlphaTests",
    "FixA4HierarchicalFwerTests",
    "FixA4MetaAnalyzeTests",
    "FixA4ResultVerdictTests",
    "FixA4SuiteFactorErrorTests",
    "FixA5MetaSensitivityDocTests",
    "FixA5PlotCompareInputHandlingTests",
    "FixA5PreregistrationAdofNullTests",
    "FixA5ThresholdValidationTests",
    "FixA6AblationGapAllFailedTests",
    "FixA6PreregistrationAbbrevTests",
    "FixA6ReadinessOverBudgetTests",
    "FixA6ReadinessParserWiringTests",
    "FixA6RestrictedPermutationToleranceTests",
    "FixLeadCliValidationTests",
    "FixLeadCoercionOverflowTests",
    "FixLeadMainflowAbbrevPreregistrationTests",
    "FixLeadSequentialLooksTests",
    "FixLeadTrajectoryAlphaTests",
    "FragilitySummaryBlockerTextTests",
    "GroupClusterRegressionTests",
    "GroupHealthExcludedTests",
    "HierarchicalFwerInvalidPValueTests",
    "HierarchicalMetaUnitEstimatesTests",
    "HierarchicalMetaWindowAcceptanceTests",
    "HierarchicalMultiplicityTests",
    "HolmAdjustTests",
    "InputShufflingControlTests",
    "JsonSchemasDocTests",
    "LoopDepthForwardingTests",
    "ManifestGroupIdBoundsTests",
    "MarginSensitivityNegativeSeTests",
    "MetaAnalysisDedupRound3Tests",
    "MetaAnalysisExtensionTests",
    "MetaAnalysisWiringTests",
    "MixtureEffectiveSupportTests",
    "MixtureUnachievableTargetTests",
    "ModelRound2CliModeConflictTests",
    "ModelRound2CliOptionTests",
    "ModelRound2MetricCategoryTests",
    "ModelRound2RoutingGuardTests",
    "ModelRound2ScalingLawTests",
    "MultiMetricDirectionTests",
    "MultiScaleAblationTests",
    "NearDuplicateContainmentRecallTests",
    "NearDuplicateDataTests",
    "NegativeControlTests",
    "NegativeControlsIntegrationTests",
    "NegativeControlsUnresolvedContrastTests",
    "NumericalScaleTests",
    "PairedSignFlipCancellationTests",
    "ParetoAnalysisTests",
    "ParetoFrontierExtensionTests",
    "ParetoFrontierTests",
    "ParetoR2Tests",
    "PcurveZeroAndInvalidPTests",
    "PeekLedgerTests",
    "PilotSelectionMetricDefaultTests",
    "PowerAuditFewSeedsTests",
    "PowerPlanMarginFallbackRound2Tests",
    "PowerPlanningSeedSdTests",
    "PowerPlanningTests",
    "PreregistrationCorruptProtocolTests",
    "PreregistrationCoverageTests",
    "PreregistrationRecordRound2Tests",
    "PreregistrationRegistryStampTests",
    "PreregistrationRegistryVerifyTests",
    "PreregistrationResidualDriftRound4Tests",
    "PreregistrationTests",
    "ProcessTests",
    "ProgressiveCleaningAttributionTests",
    "ProgressiveCleaningKindsTests",
    "ProgressiveSnapshotAndStepTests",
    "PseudoreplicationDetectionTests",
    "PseudoreplicationSplitTests",
    "ReadOnlyEntryMutexTests",
    "ReadOnlyGuardPaperFlagTests",
    "ReadinessBudgetGateRecordTests",
    "ReadinessBudgetRound2Tests",
    "ReadinessGateOrderingTests",
    "ReadinessRecommendationNumberingTests",
    "RecommendCleaningFlagTests",
    "ReportIntegrationTests",
    "ReportUniqueContrastsRound4Tests",
    "ReproPackageDuplicateNameTests",
    "ReproPackageResumeProvenanceTests",
    "ReproPackageRound3Tests",
    "ReproPackageTests",
    "ReproduceScriptCommandTests",
    "ReproducibilityTests",
    "ResearchLedgerEdgeTests",
    "ResplitCutCandidatesTests",
    "ResplitGroupCutCandidateTests",
    "RestrictedPermutationTightToleranceTests",
    "ResultVerdictTests",
    "ResultsAnalysisDiagnosticsTests",
    "ResumeBatchAndMarginEndToEndTests",
    "ResumeMissingRngStateWarningTests",
    "ReviewFixCompareTests",
    "ReviewFixDataTests",
    "ReviewFixDocumentMaskTests",
    "ReviewFixRoutingTests",
    "ReviewFixScalerTests",
    "ReviewFixStatsTests",
    "RobustLocationEstimatorTests",
    "Round2CoverageRatchetTargetTests",
    "Round2DocReferenceFenceTests",
    "Round2EffectiveSeedsValidationTests",
    "Round2JsonSchemasDocsTests",
    "Round2PlotCompareTests",
    "Round2PreregistrationBudgetMatchTests",
    "Round2ReadmeCodemetaTests",
    "Round3AblationGapFillCommonSeedTests",
    "Round3BaselineAdequacyDeadBranchTests",
    "Round3ConclusionCardAttritionTests",
    "Round3CrossMetricZeroEffectTests",
    "Round3GroupLengthCleaningTests",
    "Round3GroupLengthIncludeTestTests",
    "Round3NearDuplicateThresholdTests",
    "Round3PreregistrationSchemaConsistencyTests",
    "Round3ResplitTestRegionTests",
    "Round3ScorecardVerdictTests",
    "Round3StatsBcaStatisticTests",
    "Round3StatsEggerTests",
    "Round3StatsMetaEligibilityTests",
    "Round3StatsSobolTests",
    "Round3SummarizeEffectiveScriptTests",
    "Round4HierarchicalMultiplicityTests",
    "Round4JointMetricAlphaTests",
    "Round4PilotSizeRequiredSeedsTests",
    "Round4PosthocDedupTests",
    "Round4PowerPlanPerformanceTests",
    "Round4ResplitAllDiscardedTests",
    "Round4ScorecardTrainNearDuplicateTests",
    "Round4SobolTranslationTests",
    "Round4StatisticalBaselineDataCardTests",
    "Round4TostPowerFastPathTests",
    "Round4TrainingTestSealingTests",
    "RoutingSetBoolTests",
    "RoutingSpecializationFdrTests",
    "RoutingTests",
    "RunAuditTests",
    "RunInfluenceContrastTests",
    "RunInfluencePosthocScriptTests",
    "RunInfluenceProfileTests",
    "RunInfluenceReportTests",
    "RunOrderCorruptSeedTests",
    "RunnerHypothesisGateTests",
    "ScalingCliWhitelistTests",
    "SchemaCodeConsistencyTests",
    "SchemaOptionalNullTests",
    "SchemaStructureTests",
    "SeedSetGuardTests",
    "SeedStabilityMinSeedsTests",
    "SelectionInflationCoverageDimensionTests",
    "SelectionInflationOptionTests",
    "SelectionInflationScaleInvarianceTests",
    "SelectionInflationStatisticsTests",
    "SelectionInflationSummaryTests",
    "SelectionPlotScriptTests",
    "SelectionPosthocScriptTests",
    "SensitivityRobustnessTests",
    "SequentialAnalysisClaimTests",
    "SequentialAnalysisTests",
    "SequentialNormalizeTests",
    "SequentialUnhashableSeedTests",
    "SobolFormatTests",
    "SobolIndicesTests",
    "SobolOptionsTests",
    "StatisticalConstantsTests",
    "StatisticsTests",
    "StripSweepArgsExtraFlagsTests",
    "SubpopulationIndexTests",
    "SuiteAblationOptInTests",
    "SweepArgAbbreviationTests",
    "SwiGLUMixedFreezeTests",
    "TestLedgerEnvironmentTests",
    "TimeToQualityAggregateIntegrationTests",
    "TimeToQualityCliWiringTests",
    "TimeToQualityCoverageDimensionTests",
    "TimeToQualityFirstPassageTests",
    "TimeToQualityIncomparableTargetTests",
    "TimeToQualityOptionTests",
    "TimeToQualityPairStatisticsTests",
    "TimeToQualityPreregistrationTests",
    "TimeToQualityRunAnalysisTests",
    "TimeToQualityUnigramRelativeTests",
    "TrainTextIntegritySeparatorTests",
    "TrajectoryCliWiringTests",
    "TrajectoryCoverageTests",
    "TrajectoryEffectTests",
    "TrajectoryExclusionTests",
    "TrajectorySeedDiagnosticsTests",
    "UnblindAnalysisTests",
    "VerdictAlignmentTests",
    "WelchEquivalenceSeedCountRound3Tests",
    "WindowPredictionIntervalTests",
    "WindowSizeSensitivityTests",
    "ZeroWeightControlTests",
    "_DesignPreparationTestsBase",
]
