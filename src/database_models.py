from sqlalchemy import create_engine, Column, Integer, BigInteger, String, Float, DateTime, Boolean, Text, ForeignKey, JSON, Index, LargeBinary
from sqlalchemy.orm import declarative_base, relationship, sessionmaker, joinedload
from datetime import datetime, timezone
import uuid

# pgvector gives fast nearest-neighbor similarity over the clip fingerprint.
# Guarded so this module still imports before the extension is installed; when
# pgvector isn't available the vector falls back to JSON (similarity disabled
# until you `pip install pgvector` + `CREATE EXTENSION vector`).
try:
    from pgvector.sqlalchemy import Vector
    _HAS_PGVECTOR = True
except ImportError:
    Vector = None
    _HAS_PGVECTOR = False

# Number of numeric f_* features in deeplearning.build_fingerprint (the vector dim).
FINGERPRINT_DIM = 32
_VEC = Vector(FINGERPRINT_DIM) if _HAS_PGVECTOR else JSON  # similarity vector type

# First line of code determining this database
Base = declarative_base()


# Table for various platforms
class Platform(Base):
    __tablename__ = 'platforms'

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(50), unique=True, nullable=False)
    api_endpoint = Column(String(500))
    rate_limit = Column(Integer, default=100)
    is_active = Column(Boolean, default=True)

    # Relationships
    streamers = relationship("Streamer", back_populates="platform")
    clip_performance = relationship("ClipPerformance", back_populates="platform")
    # Index Queries
    __table_args__ = (Index('idx_platform_active', 'is_active'),)


# Table for Brand Creator. One Person might have multiple accounts
class Creator(Base):
    __tablename__ = 'creators'
    ''' Every Class Needs an ID for a new Datatable'''
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(200), nullable=False)
    display_name = Column(String(100))

    # General information
    primary_platform = Column(String(50))
    total_cross_platform_followers = Column(Integer, default=0)
    content_category = Column(JSON)
    # Metadata
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc),
                        onupdate=lambda: datetime.now(timezone.utc))
    # Relations between other tables
    platform_accounts = relationship("Streamer", back_populates="creator")
    # Index Tables to make searching much faster
    __table_args__ = (
        Index('idx_creator_creator', 'name'),
        Index('idx_creator_active', 'is_active'),
        Index('idx_creator_updated', 'updated_at'))


# Streamer class. Various different accounts underneath the same Creator
class Streamer(Base):
    __tablename__ = 'streamers'

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    creator_id = Column(String, ForeignKey('creators.id'), nullable=False)

    # Platform specific information
    platform_id = Column(String, ForeignKey('platforms.id'), nullable=False)
    platform_name = Column(String(150), nullable=False)
    platform_user_id = Column(String(200))
    username = Column(String(200), nullable=False)
    # Platform information
    follower_count = Column(Integer, default=0)
    average_viewers = Column(Integer, default=0)
    subscriber_count = Column(Integer, default=0)
    verification_status = Column(String(50))
    # How this account was linked to its Creator (Auto -> OAuth -> Manual) and
    # whether the cross-platform link may be shown PUBLICLY (creator-vs-clipper
    # privacy — e.g. Quad keeps an alt's link private).
    match_method = Column(String(20), default='auto')   # auto | oauth | manual
    match_confidence = Column(Float, default=0.0)        # 0-1; 1.0 = OAuth-verified
    is_public = Column(Boolean, default=False)           # expose the link publicly?
    # Account information
    name = Column(String(200))
    display_name = Column(String(200))
    profile_image_url = Column(String(1000))
    bio = Column(Text)
    last_activity = Column(DateTime)
    # Monitoring settings
    is_active = Column(Boolean, default=True)
    monitoring_enabled = Column(Boolean, default=True)
    min_viral_threshold = Column(Float, default=5.0)
    # Timestamps
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc),
                        onupdate=lambda: datetime.now(timezone.utc))
    # Relations between other charts
    creator = relationship("Creator", back_populates="platform_accounts")
    platform = relationship("Platform", back_populates="streamers")
    streams = relationship("Stream", back_populates="streamer")
    clips = relationship("Clip", back_populates="streamer")
    video_queue = relationship("VideoQueue", back_populates="streamer")

    __table_args__ = (
        Index('idx_platform_username', 'platform_id', 'username', unique=True),
        Index('idx_streamer_active', 'is_active'),
        Index('idx_streamer_monitoring', 'monitoring_enabled'),
        Index('idx_streamer_creator', 'creator_id'),
        Index('idx_streamer_updated', 'updated_at')
    )
    '''Method that sets display name as the Creator username, or platform specific name.
        Creator ID will link the different accounts of same creator/brand'''
    def get_display_name(self):
        return self.display_name or self.creator.display_name


# Tells the AI if videos have been watched or not. We don't want duplicate videos regardless of platform
class VideoQueue(Base):
    __tablename__ = 'video_queue'
    # Information when accessing the platform/creator
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    streamer_id = Column(String, ForeignKey('streamers.id'), nullable=False)
    video_url = Column(String(1000), nullable=False)
    platform_video_id = Column(String(200))
    content_type = Column(String(20), default='video')
    parent_stream_id = Column(String, ForeignKey('streams.id'))
    sequence_number = Column(Integer, nullable=True)
    # Lifecycle for live->VOD: capturing (live in progress) -> partial (ended
    # early) -> completed (full VOD). Re-analysis UPSERTS by platform_video_id, so
    # a completed VOD replaces an earlier partial one (relations preserved).
    status = Column(String(20), default='completed')   # capturing | partial | completed
    niche_id = Column(String, ForeignKey('niches.id'), nullable=True)
    # Simple Process to determine if the video was processed, and how many clips were made
    is_processed = Column(Boolean, default=False)  # False = unwatched, True = watched
    clips_generated = Column(Integer, default=0)  # How many clips AI created from this video
    # Simple Video Metadata
    title = Column(String(500))
    duration = Column(Integer)
    upload_date = Column(DateTime)
    thumbnail_url = Column(String(1000))
    # Timestamps
    stream_start_timestamp = Column(Integer, nullable=True)
    stream_end_timestamp = Column(Integer, nullable=True)
    discovered_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    processed_at = Column(DateTime)
    # Relationships
    streamer = relationship("Streamer", back_populates="video_queue")
    clips = relationship("Clip", back_populates="source_video")

    __table_args__ = (
        Index('idx_queue_processed', 'is_processed'),
        Index('idx_queue_streamer_processed', 'streamer_id', 'is_processed'),
        Index('idx_queue_discovered', 'discovered_at'),
        Index('idx_queue_stream_sequence', 'parent_stream_id', "sequence_number"),
        Index('idx_queue_status', 'status'),
        Index('idx_queue_platform_video', 'platform_video_id', unique=True),  # upsert key
    )


class Stream(Base):
    __tablename__ = 'streams'
    # Information when accessing the Streamer
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    streamer_id = Column(String, ForeignKey('streamers.id'), nullable=False)
    platform_stream_id = Column(String(200))
    # Stream information
    title = Column(String(500))
    category = Column(String(100))
    is_live = Column(Boolean, default=False)
    # Lifecycle: a live stream ends -> becomes a VOD. status tracks that, and
    # resulting_vod_id points at the VideoQueue row the finished stream became.
    status = Column(String(20), default='live')   # live | partial | completed
    # use_alter + named: breaks the streams<->video_queue circular FK so SQLAlchemy
    # can order CREATE/DROP (this link is set after the fact, post-stream).
    resulting_vod_id = Column(
        String,
        ForeignKey('video_queue.id', use_alter=True, name='fk_stream_resulting_vod'),
        nullable=True,
    )
    # Real-time metrics
    current_viewers = Column(Integer, default=0)
    peak_viewers = Column(Integer, default=0)
    chat_messages_per_minute = Column(Float, default=0.0)
    # Calculated metrics
    average_viewers = Column(Integer, default=0)
    total_duration = Column(Integer, default=0)
    # Time-stamps
    started_at = Column(DateTime)
    ended_at = Column(DateTime)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    # Relations between this class and others
    streamer = relationship("Streamer", back_populates="streams")
    clips = relationship("Clip", back_populates="stream")

    __table_args__ = (
        Index('idx_stream_live', 'is_live'),
        Index('idx_stream_started', 'started_at'),
        Index('idx_stream_streamer', 'streamer_id'))


class Clip(Base):
    __tablename__ = 'clips'
    # Information about clips class
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    streamer_id = Column(String, ForeignKey('streamers.id'), nullable=False)
    stream_id = Column(String, ForeignKey('streams.id'), nullable=True)
    source_video_id = Column(String, ForeignKey('video_queue.id'), nullable=True)
    # Metadata information regarding the clip
    title = Column(String(500))
    duration = Column(Integer, nullable=False)
    start_time = Column(Integer, default=0)
    end_time = Column(Integer)
    # File Information Regarding Clip Path
    file_path = Column(String(1000))
    thumbnail_path = Column(String(1000))
    file_size = Column(Integer)
    # AI Calculated Information
    ai_viral_score = Column(Float, default=0.0)
    ai_confidence = Column(Float, default=0.0)
    platform_format = Column(JSON)
    # AI Suggested Information
    ai_title = Column(String(250))
    ai_captions = Column(JSON)  # Different AI Captions based off where I'll post
    ai_hashtags = Column(JSON)
    final_captions = Column(String(5000))
    # Key Points detected that added this clip into the database
    visual_features = Column(JSON)
    audio_features = Column(JSON)
    text_analysis = Column(JSON)
    # Consolidated multi-modal fingerprint (deeplearning.build_fingerprint): the
    # 32 numeric f_* features + transcript/OCR text + chat. The canonical ML input,
    # DB record, and similarity source.
    fingerprint = Column(JSON)
    fingerprint_vector = Column(_VEC)          # pgvector similarity NN (JSON fallback)
    chat_features = Column(JSON)               # Twitch chat velocity/hype/chatters
    # Where it was posted (for performance tracking) + which model scored it.
    posted_platform_id = Column(String, ForeignKey('platforms.id'), nullable=True)
    posted_url = Column(String(1000))
    posted_at = Column(DateTime)
    model_version = Column(String(50))         # model that scored it (versioning/drift)
    # Status of the clip
    status = Column(String(50), default='pending')
    reviewed_by = Column(DateTime)
    notes = Column(Text)
    # When the clip was created, and when the database was updated
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc),
                        onupdate=lambda: datetime.now(timezone.utc))
    # Relations
    streamer = relationship("Streamer", back_populates="clips")
    stream = relationship("Stream", back_populates="clips")
    source_video = relationship("VideoQueue", back_populates="clips")
    performance = relationship("ClipPerformance", back_populates="clip")
    clip_connections = relationship("ClipConnection", foreign_keys='ClipConnection.clip_id', back_populates="clip")

    __table_args__ = (
        Index('idx_clips_viral_score', 'ai_viral_score'),
        Index('idx_clips_status_created', 'status', 'created_at'),
        Index('idx_clips_streamer', 'streamer_id'),
        Index('idx_clips_created', 'created_at'),
        Index('idx_clips_status', 'status'),
    )


class ClipConnection(Base):
    __tablename__ = 'clip_connections'
    # Information regarding different clips that connect
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    clip_id = Column(String, ForeignKey('clips.id'), nullable=False)
    related_clip_id = Column(String, ForeignKey('clips.id'), nullable=False)
    # Different Connections a Clip can have
    relationship_type = Column(String(50))  # Same Video, Trend, Creator, etc
    similarity_score = Column(Float, default=0.0)   # 0-1 determining how similar a video is
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    # Relationships
    clip = relationship("Clip", foreign_keys="ClipConnection.clip_id", back_populates='clip_connections')
    related_clip = relationship("Clip", foreign_keys="ClipConnection.related_clip_id")

    __table_args__ = (
        Index('idx_connection_clip', 'clip_id'),
        Index('idx_connection_related', 'related_clip_id'),
        Index('idx_connection_type', 'relationship_type')
    )


class ClipPerformance(Base):
    __tablename__ = 'clip_performance'
    # Information based off Clip Performances
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    clip_id = Column(String, ForeignKey('clips.id'), nullable=False)
    platform_id = Column(String, ForeignKey('platforms.id'), nullable=False)
    platform_post_id = Column(String(200))  # Platform's post ID
    # TIME-SERIES: this table is APPEND-ONLY — one snapshot row per poll, so we can
    # compute engagement velocity (Δ between snapshots) and recency-weight training.
    # `source` marks shallow PUBLIC metrics vs deep CREATOR (OAuth) analytics.
    recorded_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    source = Column(String(20), default='public')   # public | creator
    # Clip Metrics
    views = Column(Integer, default=0)
    likes = Column(Integer, default=0)
    comments = Column(Integer, default=0)
    shares = Column(Integer, default=0)
    saves = Column(Integer, default=0)
    # Calculated Metrics
    engagement_rate = Column(Float, default=0.0)  # Calculated Engagement Rate of the Video
    viral_coefficient = Column(Float, default=0.0)  # shares/views
    like_to_view_ratio = Column(Float, default=0.0)
    comment_to_view_ratio = Column(Float, default=0.0)
    share_to_view_ratio = Column(Float, default=0.0)
    completion_rate = Column(Float, default=0.0)
    # Performance over a period of time
    views_24h = Column(Integer, default=0)
    views_7d = Column(Integer, default=0)
    peak_hourly_views = Column(Integer, default=0)
    # Platform-specific information
    algorithm_boost = Column(Boolean, default=False)
    monetization_enabled = Column(Boolean, default=False)
    revenue_generated = Column(Float, default=0.0)
    # Timestamps
    posted_at = Column(DateTime)
    last_updated = Column(DateTime, default=lambda: datetime.now(timezone.utc),
                          onupdate=lambda: datetime.now(timezone.utc))
    # Relationships
    clip = relationship("Clip", back_populates="performance")
    platform = relationship("Platform", back_populates="clip_performance")

    __table_args__ = (
        Index('idx_performance_platform_views', 'platform_id', 'views'),
        Index('idx_performance_clip', 'clip_id'),
        Index('idx_performance_clip_recorded', 'clip_id', 'recorded_at'),  # time-series scans
        Index('idx_performance_posted', 'posted_at'),
        Index('idx_performance_engagement', 'engagement_rate'),
    )


# ===========================================================================
# CONTENT DOMAIN — niche taxonomy
# ===========================================================================
class Niche(Base):
    """Platform-agnostic niche/genre. 'gaming/Marvel Rivals' is ONE niche whether
    on Twitch, YouTube or TikTok — so cross-platform grouping is 1:1 ('no lag')."""
    __tablename__ = 'niches'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(100), unique=True, nullable=False)   # canonical name
    parent_id = Column(String, ForeignKey('niches.id'), nullable=True)  # sub-genres
    platform_aliases = Column(JSON)   # {"twitch": [...], "youtube": [...], "tiktok": [...]}
    description = Column(Text)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    __table_args__ = (Index('idx_niche_name', 'name'), Index('idx_niche_parent', 'parent_id'))


# ===========================================================================
# ACCOUNT DOMAIN — tool users + OAuth-connected accounts (PRIVATE / encrypted)
# Kept separate from the content domain so a leak here never exposes content data.
# ===========================================================================
class User(Base):
    """A user of the tool (login). May also BE an analyzed Creator (subject) —
    linked via creator_id when it's the same person."""
    __tablename__ = 'users'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    email = Column(String(320), unique=True, nullable=False)
    display_name = Column(String(200))
    creator_id = Column(String, ForeignKey('creators.id'), nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    connected_accounts = relationship("ConnectedAccount", back_populates="user")
    __table_args__ = (Index('idx_user_email', 'email'), Index('idx_user_creator', 'creator_id'))


class ConnectedAccount(Base):
    """An OAuth-connected platform account. Multiple per platform allowed (several
    YT/TikTok/Twitch channels). Tokens are ENCRYPTED at rest — never plaintext or
    logged. `is_public` controls whether the cross-platform link may be shown."""
    __tablename__ = 'connected_accounts'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String, ForeignKey('users.id'), nullable=False)
    platform_id = Column(String, ForeignKey('platforms.id'), nullable=False)
    streamer_id = Column(String, ForeignKey('streamers.id'), nullable=True)  # content-side link
    platform_account_id = Column(String(200))
    handle = Column(String(200))
    # ENCRYPTED OAuth credentials (store ciphertext only).
    access_token_enc = Column(Text)
    refresh_token_enc = Column(Text)
    token_expires_at = Column(DateTime)
    scopes = Column(JSON)
    can_post = Column(Boolean, default=False)            # OAuth granted posting
    can_read_analytics = Column(Boolean, default=False)  # deep creator analytics
    is_public = Column(Boolean, default=False)           # expose link publicly?
    connected_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    user = relationship("User", back_populates="connected_accounts")
    __table_args__ = (
        Index('idx_connacct_user', 'user_id'),
        Index('idx_connacct_platform', 'platform_id'),
        Index('idx_connacct_streamer', 'streamer_id'),
    )


# ===========================================================================
# ML-OPS DOMAIN — model versioning, prediction log, concept-drift monitoring
# ===========================================================================
class ModelVersion(Base):
    """A trained model snapshot. Stamped on every prediction so we know which
    model made a call, can compare versions, and roll back on drift."""
    __tablename__ = 'model_versions'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    version = Column(String(50), unique=True, nullable=False)
    trained_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    label_definition = Column(String(100))   # which VERSIONED label it trained on
    feature_schema = Column(JSON)            # the f_* feature list/order at train time
    metrics = Column(JSON)                    # eval at train: NDCG@k, precision@k, lift
    notes = Column(Text)
    is_active = Column(Boolean, default=False)
    __table_args__ = (Index('idx_modelver_version', 'version'),
                      Index('idx_modelver_active', 'is_active'))


class PredictionLog(Base):
    """Every prediction + its eventual reality. The model is a RANKER, so we log
    the predicted score/rank and later the ACTUAL relative-performance percentile.
    This stream feeds NDCG / precision@k / DDM / EDDM."""
    __tablename__ = 'prediction_log'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    clip_id = Column(String, ForeignKey('clips.id'), nullable=False)
    model_version = Column(String(50))
    predicted_score = Column(Float)
    predicted_rank = Column(Integer, nullable=True)
    predicted_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    # Filled once real performance lands: relative-performance percentile (the
    # non-rigid label) + the model's error against it.
    actual_outcome = Column(Float, nullable=True)
    error = Column(Float, nullable=True)
    outcome_recorded_at = Column(DateTime, nullable=True)
    clip = relationship("Clip")
    __table_args__ = (
        Index('idx_predlog_clip', 'clip_id'),
        Index('idx_predlog_model', 'model_version'),
        Index('idx_predlog_predicted', 'predicted_at'),
    )


class DriftMonitor(Base):
    """The warning system. Periodic drift stats per model (optionally per niche):
      - method='ks'     -> Kolmogorov-Smirnov on feature distributions (DATA drift,
                           label-free -> earliest alarm)
      - method='ddm'/'eddm' -> error-rate control limits (CONCEPT drift)
      - method='ndcg'/'precision_at_k'/'lift' -> ranking-quality / business north-star
    status flips ok -> warning -> drift to trigger recency-weighted retraining."""
    __tablename__ = 'drift_monitor'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    model_version = Column(String(50))
    niche_id = Column(String, ForeignKey('niches.id'), nullable=True)
    method = Column(String(20))              # ks | ddm | eddm | ndcg | precision_at_k | lift
    window_start = Column(DateTime)
    window_end = Column(DateTime)
    statistic = Column(Float)                # KS stat / error rate / NDCG / lift
    warning_threshold = Column(Float)
    drift_threshold = Column(Float)
    status = Column(String(20), default='ok')   # ok | warning | drift
    detail = Column(JSON)
    computed_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    __table_args__ = (
        Index('idx_drift_model', 'model_version'),
        Index('idx_drift_status', 'status'),
        Index('idx_drift_computed', 'computed_at'),
    )


class FeatureSnapshot(Base):
    """Reference distribution of the fingerprint features over a time window (per
    niche). KS compares a recent window against a reference snapshot to catch DATA
    drift (the content world shifting) BEFORE any outcomes arrive."""
    __tablename__ = 'feature_snapshots'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    niche_id = Column(String, ForeignKey('niches.id'), nullable=True)
    window_start = Column(DateTime)
    window_end = Column(DateTime)
    feature_stats = Column(JSON)   # per-feature mean/std/percentiles (or histogram)
    sample_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    __table_args__ = (
        Index('idx_featsnap_niche', 'niche_id'),
        Index('idx_featsnap_window', 'window_start', 'window_end'),
    )


# ===========================================================================
# MEDIA-GRAPH DOMAIN — the cross-platform training corpus (separate from the
# product pipeline above). Nodes = ANY scraped media (Twitch VOD, YouTube video,
# Short, TikTok); edges = "derived from" (a clip → the source window it came from).
# This is where the aligner writes; M3 reads it to build (X, y).
# ===========================================================================
class MediaNode(Base):
    """One scraped media item on any platform, with its fingerprints + a soft-metric
    snapshot at scrape time. Video files are NOT stored — only the compact
    fingerprints (alignment fp on disk via align_fp_path; content fp inline)."""
    __tablename__ = 'media_nodes'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    platform = Column(String(20))            # twitch | youtube | tiktok
    media_type = Column(String(20))          # vod | video | short | clip
    external_id = Column(String(200))        # the platform's own id
    url = Column(String(1000))
    title = Column(String(500))
    duration = Column(Integer)               # seconds
    creator_handle = Column(String(200))     # for streamer-scoped candidate narrowing
    niche_id = Column(String, ForeignKey('niches.id'), nullable=True)
    # soft-metric snapshot (the label source; views/likes/comments/shares — NO retention)
    views = Column(Integer)
    likes = Column(Integer)
    comments = Column(Integer)
    shares = Column(Integer)
    metrics_captured_at = Column(DateTime)
    # fingerprints — content (32-dim, for similarity) inline; alignment fp on disk
    content_fingerprint = Column(JSON)
    content_vector = Column(_VEC)
    align_fp_path = Column(String(1000))     # pointer to time-indexed alignment fp file
    stored_path = Column(String(1000))       # the kept LOW-RES source video (object-storage key/path) —
                                             # the backbone: reused for index/confirm/mine/clip, deletion-proof
    motion_curve = Column(LargeBinary)       # precomputed frame-diff motion curve (float32 bytes) — lets the
    motion_dt = Column(Float)                # visual side NARROW (not just confirm) when audio fails (reactions)
    transcript_text = Column(Text)
    scraped_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    # work queue — workers claim rows via SELECT ... FOR UPDATE SKIP LOCKED so
    # scrape/shazam parallelize safely and resume after a crash (stale claims expire)
    index_status = Column(String(16), default="pending")   # pending|claimed|done|failed|skip
    trace_status = Column(String(16), default="pending")   # pending|claimed|done|no_source|failed|skip
    index_claimed_at = Column(DateTime)
    trace_claimed_at = Column(DateTime)
    work_error = Column(Text)
    __table_args__ = (
        Index('idx_medianode_platform_extid', 'platform', 'external_id', unique=True),
        Index('idx_medianode_creator', 'creator_handle'),
        Index('idx_medianode_type', 'media_type'),
        Index('idx_medianode_index_status', 'index_status'),
        Index('idx_medianode_trace_status', 'trace_status'),
    )


class MediaEdge(Base):
    """A 'derived from' link: child (clip/short/video) came from parent (source) at
    offset_seconds, with a confidence + which method found it. Twitch-native edges
    are confidence 1.0; aligned ones carry per-signal detail and get human-verified
    when uncertain. This graph is what turns scraped clips into labels on VODs."""
    __tablename__ = 'media_edges'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    child_id = Column(String, ForeignKey('media_nodes.id'), nullable=False)
    parent_id = Column(String, ForeignKey('media_nodes.id'), nullable=False)
    offset_seconds = Column(Float)           # where in the parent the child starts
    confidence = Column(Float, default=0.0)  # 0-1 (max-signal / fused)
    method = Column(String(30))              # twitch_native | audio | visual | transcript | fused | manual | segment_trace
    relation = Column(String(20))            # clipped_from (child IS a cut of parent) |
                                             # contains (child EMBEDS parent footage: reaction/compilation)
    verified = Column(Boolean, default=False)  # human-confirmed
    detail = Column(JSON)                     # per-signal {offset, score}; segment_trace: {coverage, segments[]}
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    __table_args__ = (
        Index('idx_mediaedge_child_parent', 'child_id', 'parent_id', unique=True),
        Index('idx_mediaedge_parent', 'parent_id'),
        Index('idx_mediaedge_verified', 'verified'),
    )


class TrainingExample(Base):
    """One mined (X, y) row: a fingerprinted SOURCE WINDOW + its label. Positives =
    windows that became a clip (label from the clip's relative views); negatives =
    sampled un-clipped windows. The M4 trainer READS these; the miner only WRITES
    them — no training happens at mine time. Platform-agnostic (Twitch now,
    YouTube/TikTok once their edges exist)."""
    __tablename__ = 'training_examples'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    source_node_id = Column(String, ForeignKey('media_nodes.id'), nullable=False)
    platform = Column(String(20))
    window_start = Column(Float)
    window_end = Column(Float)
    is_positive = Column(Boolean, default=False)
    label = Column(Float)                 # y: relative-outperformance target
    clip_views = Column(Integer)          # null for negatives
    baseline_views = Column(Float)
    fingerprint = Column(JSON)            # content fingerprint (what was sensed)
    model_input = Column(JSON)            # X: the 36-dim input vector
    model_input_dim = Column(Integer)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    __table_args__ = (
        Index('idx_trainex_source', 'source_node_id'),
        Index('idx_trainex_positive', 'is_positive'),
    )


class LandmarkIndex(Base):
    """The 'Shazam library' — an inverted audio-landmark index: hash → which source
    + when. One row per landmark. The B-tree on `hash` lets a clip's thousands of
    hashes be matched against the WHOLE corpus in one query, so any clip traces to
    its source regardless of who posted it (the third-party-tracking core)."""
    __tablename__ = 'landmark_index'
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    hash = Column(BigInteger, nullable=False)
    source_id = Column(String, ForeignKey('media_nodes.id'), nullable=False)
    t_seconds = Column(Float, nullable=False)
    __table_args__ = (
        Index('idx_landmark_hash', 'hash'),          # the lookup index (the magic)
        Index('idx_landmark_source', 'source_id'),   # so we can tell if a source is indexed
    )


class TranscriptIndex(Base):
    """N-gram inverted index — 'Shazam for words'. Rescues audio-swapped TikToks:
    when the audio is a trending sound (so the landmark index fails), the spoken
    WORDS still match the source. ngram = crc32 of an N-word phrase; the B-tree on
    it gives the same fast corpus-wide lookup as the audio index."""
    __tablename__ = 'transcript_index'
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    ngram = Column(BigInteger, nullable=False)        # crc32 of the N-word phrase
    source_id = Column(String, ForeignKey('media_nodes.id'), nullable=False)
    t_seconds = Column(Float, nullable=False)
    __table_args__ = (
        Index('idx_transcript_ngram', 'ngram'),
        Index('idx_transcript_source', 'source_id'),
    )


''' Database utility functions. Various methods to have the engine properly running '''


# Method to create the database engine. Defaults connection to database
def create_database_engine(db_url: str = "postgresql+psycopg://localhost/viral_clipper_dev",
                           echo: bool = False):
    engine = create_engine(db_url, echo=echo)
    return engine


# Method to create all tables that I previously had coded above
def create_tables(engine):
    Base.metadata.create_all(engine)
    print("✅ All tables created successfully!")


# Creating a database session that executes queries
def get_session(engine):
    session = sessionmaker(bind=engine)
    return session()


# Method that gathers the analytical information of a Creator
def get_creator_cross_platform_analytics(creator_id: str, session):
    # Find the creator based off the ID
    creator = session.query(Creator)\
        .options(
        joinedload(Creator.platform_accounts)
        .joinedload(Streamer.platform),
        joinedload(Creator.platform_accounts)
        .joinedload(Streamer.clips)
        .joinedload(Clip.performance))\
        .filter_by(id=creator_id).first()
    if not creator:
        return None
    # Analytical information
    analytics = {
        "creator_name": creator.name,
        "total_followers": 0,
        "platforms": {},
        "cross_platform_viral_clips": 0,
        "best_performing_platform": None
    }
    # Loops through the creators platform accounts
    for account in creator.platform_accounts:
        platform_name = account.platform.name
        # After setting platform to the account platform name, you get access to all the youtubers clips
        clips = account.clips
        total_views = sum(sum(p.views for p in clip.performance) for clip in clips)
        # Set analytical information we can possibly retrieve
        analytics["platforms"][platform_name] = {
            "username": account.username,
            "followers": account.follower_count,
            "total_clips": len(clips),
            "total_views": total_views,
            "avg_viral_score": sum(clip.ai_viral_score for clip in clips) / len(clips) if clips else 0
        }

        analytics["total_followers"] += account.follower_count

        # Find best performing platform based off the total views and certain platform
    platforms = analytics.get("platforms")
    if platforms:
        best_platform = max(platforms.items(), key=lambda x: x[1]["total_views"])
        analytics["best_performing_platform"] = best_platform[0]

    return analytics


# Adding multiple platform accounts to specific creator
def add_creator_with_accounts(creator_name: str, platform_accounts: list, session):
    # Check if creator already exists
    existing_creator = session.query(Creator).filter_by(name=creator_name).first()
    if existing_creator:
        print(f"👤 Creator {creator_name} already exists, skipping...")
        return existing_creator

    # Create the creator/brand
    creator = Creator(name=creator_name)
    session.add(creator)
    session.flush()  # Get the creator ID

    # Search through platform accounts
    for account_data in platform_accounts:
        platform = session.query(Platform).filter_by(name=account_data["platform"]).first()
        if platform:
            # Check if this username already exists on this platform
            existing_streamer = session.query(Streamer).filter_by(
                platform_id=platform.id,
                username=account_data["username"]
            ).first()

            if not existing_streamer:
                streamer = Streamer(
                    creator_id=creator.id,
                    platform_id=platform.id,
                    platform_name=platform.name,
                    username=account_data["username"],
                    follower_count=account_data.get("followers", 0),
                    display_name=account_data.get("display_name", account_data["username"])
                )
                session.add(streamer)
                print(f"📱 Added {account_data['platform']} account: {account_data['username']}")
            else:
                print(f"📱 Account {account_data['username']} on {account_data['platform']} already exists, skipping...")

    session.commit()
    return creator


def find_cross_platform_viral_patterns(creator_id: str, session):
    """Find patterns in viral content across platforms for one creator"""
    creator = session.query(Creator) \
        .options(
        joinedload(Creator.platform_accounts)
        .joinedload(Streamer.platform),
        joinedload(Creator.platform_accounts)
        .joinedload(Streamer.clips)
        .joinedload(Clip.performance)) \
        .filter_by(id=creator_id).first()

    if not creator:
        return []
    all_viral_clips = []
    for account in creator.platform_accounts:
        # Get viral clips from this platform based off specific creator ID. Viral score of 7 or above only
        viral_clips = [clip for clip in account.clips if clip.ai_viral_score > 7.0]
        # For every clip you gain the various information
        for clip in viral_clips:
            total_views = sum(p.views for p in clip.performance)
            if total_views > 50000:  # Viral threshold
                all_viral_clips.append({
                    'clip': clip,
                    'platform': account.platform.name,
                    'views': total_views,
                    'features': clip.visual_features
                })
    return all_viral_clips


# Return all unwatched videos by my AI. is_processed=False so video hasn't been watched
def get_unwatched_videos(streamer_id: str, session, limit: int = 10):
    """Get videos that AI hasn't analyzed yet"""
    return session.query(VideoQueue).filter_by(
        streamer_id=streamer_id,
        is_processed=False
    ).limit(limit).all()


# Once the video gets processed, Based off the various clips added, I add information based off the video
def mark_video_as_processed(video_id: str, session, clips_created: int = 0):
    """Mark video as analyzed by AI"""
    video = session.query(VideoQueue).filter_by(id=video_id).first()
    if video:
        video.is_processed = True
        video.processed_at = datetime.now(timezone.utc)
        video.clips_generated = clips_created
        session.commit()


def process_queue(session):
    queue_items = session.query(VideoQueue).filter_by(is_processed=False).order_by(
        VideoQueue.discovered_at
    ).all()

    for item in queue_items:
        if item.content_type == 'video':
               pass #   process_complete_video(item)
        elif item.content_type == 'stream_segment':
                pass #   process_stream_segment(item)
    pass # TODO: Processes the queue and tells VideoQueue if its a stream_segement or video


def get_connected_segments(stream_id, session):
    return session.query(VideoQueue).filter_by(
        parent_stream_id=stream_id,
        is_processed=True
    ).order_by(VideoQueue.sequence_number).all()


def create_continuous_narrative(segments):
    pass #TODO: Create continious narrative from clips, using queue numbers and stream ID


# Live Stream Script
def add_stream_segments(stream_id, streamer_id, session, segment_urls):
    for i, segment_url in enumerate(segment_urls):
        segment = VideoQueue(
            streamer_id=streamer_id,
            video_url=segment_url,
            content_type='stream_segment',
            parent_stream_id=stream_id,
            sequence_number=i,
            stream_start_timestamp=i * 1800,  # 30-minute segments
            stream_end_timestamp=(i + 1) * 1800
        )
        session.add(segment)


# Static Content Script
def add_youtube_video(video_url, session, streamer_id):
    video_queue_item = VideoQueue(
        streamer_id=streamer_id,
        video_url=video_url,
        content_type='video',
        # parent_stream_id=None, sequence_number=None
    )
    session.add(video_queue_item)


# Find connections based off relationship type
def find_similar_clips(clip_id: str, session, theme_type: str = None):
    """Find clips connected by theme/style using bidirectional connections"""
    connections = session.query(ClipConnection).filter_by(clip_id=clip_id)

    if theme_type:
        connections = connections.filter_by(relationship_type=theme_type)

    return connections.all()


if __name__ == "__main__":
    # Test database creation
    try:
        print("🏗️ Creating enhanced database schema...")
        db_engine = create_database_engine()
        create_tables(db_engine)

        # Get a session
        db_session = get_session(db_engine)

        # Add sample platforms
        platforms_data = [
            {"name": "twitch", "api_endpoint": "https://api.twitch.tv/helix", "rate_limit": 800},
            {"name": "youtube", "api_endpoint": "https://www.googleapis.com/youtube/v3", "rate_limit": 100},
            {"name": "tiktok", "api_endpoint": "https://open-api.tiktok.com/platform", "rate_limit": 50},
        ]

        # Create platform objects
        for platform_data in platforms_data:
            existing_platform = db_session.query(Platform).filter_by(name=platform_data["name"]).first()
            if not existing_platform:
                test_platform = Platform(**platform_data)
                db_session.add(test_platform)
                print(f"📱 Added platform: {platform_data['name']}")
            else:
                print(f"📱 Platform {platform_data['name']} already exists, skipping...")

        db_session.commit()
        print("📱 Sample platforms added!")

        # Example: Add KaiCenat with multiple platform accounts
        print("👤 Adding KaiCenat with multiple accounts...")
        add_creator_with_accounts("KaiCenat", [
            {"platform": "twitch", "username": "kaicenat", "followers": 100000},
            {"platform": "tiktok", "username": "kai_cenat", "followers": 5000000},
            {"platform": "youtube", "username": "KaiCenatOfficial", "followers": 2000000}
        ], db_session)

        # Example: Add MrBeast
        print("👤 Adding MrBeast with multiple accounts...")
        add_creator_with_accounts("MrBeast", [
            {"platform": "youtube", "username": "MrBeast", "followers": 200000000},
            {"platform": "tiktok", "username": "mrbeast", "followers": 90000000},
            {"platform": "twitch", "username": "MrBeast", "followers": 500000}
        ], db_session)

        print("✅ Sample creators and platforms added!")
        db_session.close()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()