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
    "AblationGapReportStatusTests",
    "AblationGapReportTests",
    "AnalysisPlanCoverageTests",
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
    "AuditStatsMetaAnalyzeInputTests",
    "AuditStatsSequentialBoundaryTests",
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
    "CrossDatasetEvidenceTests",
    "CrossMetricConsistencyTests",
    "CurveMeanMetricTests",
    "CurvePhenotypeCategoryTests",
    "CurveTableRatioColumnsTests",
    "DataDriftCompareTests",
    "DataDriftMonitorTests",
    "DataMethodologyTests",
    "DataMethodologyWiringTests",
    "DataPlanTests",
    "DataProvenancePreregistrationTests",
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
    "DesignSummaryPowerLineTests",
    "DeviceAllocationTests",
    "DeviceAllocationVerifyTests",
    "DocWeightingTests",
    "DockerEnvironmentTests",
    "DockerGpuEntrypointTests",
    "DomainManifestNegativeIdTests",
    "EdgeCaseRegressionTests",
    "EdgeCaseRegressionTestsPart2",
    "EffectSizeQualityLabelTests",
    "EffectiveDataWindowSourceTests",
    "EggerRegressionTests",
    "EntityManifestCoverageTests",
    "EnvironmentSnapshotTests",
    "EquivalenceMarginPowerBlockTests",
    "EvaluationWindowThresholdTests",
    "ExampleConsistencyTests",
    "ExtrapolationRiskTests",
    "FamilyCorrectionDeclaredAlphaTests",
    "FragilitySummaryBlockerTextTests",
    "GroupClusterRegressionTests",
    "HierarchicalMetaUnitEstimatesTests",
    "HierarchicalMultiplicityTests",
    "HolmAdjustTests",
    "InputShufflingControlTests",
    "MarginSensitivityNegativeSeTests",
    "MetaAnalysisExtensionTests",
    "MultiMetricDirectionTests",
    "MultiScaleAblationTests",
    "NearDuplicateContainmentRecallTests",
    "NearDuplicateDataTests",
    "NegativeControlTests",
    "NegativeControlsIntegrationTests",
    "NegativeControlsUnresolvedContrastTests",
    "NumericalScaleTests",
    "ParetoAnalysisTests",
    "ParetoFrontierExtensionTests",
    "ParetoFrontierTests",
    "PeekLedgerTests",
    "PilotSelectionMetricDefaultTests",
    "PowerAuditFewSeedsTests",
    "PowerPlanningTests",
    "PreregistrationCorruptProtocolTests",
    "PreregistrationCoverageTests",
    "PreregistrationRegistryStampTests",
    "PreregistrationRegistryVerifyTests",
    "PreregistrationTests",
    "ProcessTests",
    "ProgressiveCleaningKindsTests",
    "PseudoreplicationDetectionTests",
    "ReadinessBudgetGateRecordTests",
    "ReadinessRecommendationNumberingTests",
    "RecommendCleaningFlagTests",
    "ReportIntegrationTests",
    "ReproPackageDuplicateNameTests",
    "ReproPackageResumeProvenanceTests",
    "ReproPackageTests",
    "ReproducibilityTests",
    "ResearchLedgerEdgeTests",
    "ResplitCutCandidatesTests",
    "ResultVerdictTests",
    "ResultsAnalysisDiagnosticsTests",
    "ResumeMissingRngStateWarningTests",
    "ReviewFixCompareTests",
    "ReviewFixDataTests",
    "ReviewFixDocumentMaskTests",
    "ReviewFixRoutingTests",
    "ReviewFixScalerTests",
    "ReviewFixStatsTests",
    "RobustLocationEstimatorTests",
    "RoutingSetBoolTests",
    "RoutingSpecializationFdrTests",
    "RoutingTests",
    "RunAuditTests",
    "RunInfluenceContrastTests",
    "RunInfluencePosthocScriptTests",
    "RunInfluenceProfileTests",
    "RunInfluenceReportTests",
    "RunOrderCorruptSeedTests",
    "SchemaCodeConsistencyTests",
    "SchemaOptionalNullTests",
    "SchemaStructureTests",
    "SeedSetGuardTests",
    "SeedStabilityMinSeedsTests",
    "SelectionInflationCoverageDimensionTests",
    "SelectionInflationOptionTests",
    "SelectionInflationStatisticsTests",
    "SelectionInflationSummaryTests",
    "SelectionPlotScriptTests",
    "SelectionPosthocScriptTests",
    "SensitivityRobustnessTests",
    "SequentialAnalysisClaimTests",
    "SequentialAnalysisTests",
    "SobolFormatTests",
    "SobolIndicesTests",
    "SobolOptionsTests",
    "StatisticalConstantsTests",
    "StatisticsTests",
    "StripSweepArgsExtraFlagsTests",
    "SubpopulationIndexTests",
    "SwiGLUMixedFreezeTests",
    "TestLedgerEnvironmentTests",
    "TimeToQualityAggregateIntegrationTests",
    "TimeToQualityCliWiringTests",
    "TimeToQualityCoverageDimensionTests",
    "TimeToQualityFirstPassageTests",
    "TimeToQualityOptionTests",
    "TimeToQualityPairStatisticsTests",
    "TimeToQualityPreregistrationTests",
    "TimeToQualityRunAnalysisTests",
    "TimeToQualityUnigramRelativeTests",
    "TrajectoryCliWiringTests",
    "TrajectoryEffectTests",
    "UnblindAnalysisTests",
    "WindowSizeSensitivityTests",
    "ZeroWeightControlTests",
    "_DesignPreparationTestsBase",
]
