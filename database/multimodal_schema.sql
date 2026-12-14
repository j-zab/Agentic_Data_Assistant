IF OBJECT_ID('dbo.sv_conversations', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.sv_conversations (
        conversation_id UNIQUEIDENTIFIER NOT NULL PRIMARY KEY,
        title NVARCHAR(300) NOT NULL DEFAULT 'New conversation',
        created_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
        updated_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
    );
END;
GO

IF OBJECT_ID('dbo.sv_conversation_messages', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.sv_conversation_messages (
        message_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        conversation_id UNIQUEIDENTIFIER NOT NULL,
        role NVARCHAR(20) NOT NULL,
        content NVARCHAR(MAX) NOT NULL,
        metadata_json NVARCHAR(MAX) NULL,
        created_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),

        CONSTRAINT FK_sv_messages_conversation
            FOREIGN KEY (conversation_id)
            REFERENCES dbo.sv_conversations(conversation_id)
    );
END;
GO

IF OBJECT_ID('dbo.sv_uploaded_files', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.sv_uploaded_files (
        file_id UNIQUEIDENTIFIER NOT NULL PRIMARY KEY,
        conversation_id UNIQUEIDENTIFIER NULL,
        original_name NVARCHAR(500) NOT NULL,
        extension NVARCHAR(20) NOT NULL,
        mime_type NVARCHAR(200) NULL,
        storage_path NVARCHAR(2000) NOT NULL,
        size_bytes BIGINT NOT NULL,
        category NVARCHAR(100) NOT NULL DEFAULT 'general',
        processing_status NVARCHAR(100) NOT NULL,
        extracted_text NVARCHAR(MAX) NULL,
        preview_json NVARCHAR(MAX) NULL,
        uploaded_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),

        CONSTRAINT FK_sv_files_conversation
            FOREIGN KEY (conversation_id)
            REFERENCES dbo.sv_conversations(conversation_id)
    );
END;
GO

IF OBJECT_ID('dbo.sv_document_chunks', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.sv_document_chunks (
        chunk_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        file_id UNIQUEIDENTIFIER NOT NULL,
        chunk_index INT NOT NULL,
        chunk_text NVARCHAR(MAX) NOT NULL,
        embedding_json NVARCHAR(MAX) NULL,
        created_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),

        CONSTRAINT FK_sv_chunks_file
            FOREIGN KEY (file_id)
            REFERENCES dbo.sv_uploaded_files(file_id),

        CONSTRAINT UQ_sv_chunks_file_index
            UNIQUE (file_id, chunk_index)
    );
END;
GO

IF OBJECT_ID('dbo.sv_data_entities', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.sv_data_entities (
        entity_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        entity_type NVARCHAR(100) NOT NULL,
        entity_value NVARCHAR(500) NOT NULL,
        source_type NVARCHAR(100) NOT NULL,
        source_id NVARCHAR(100) NOT NULL,
        confidence FLOAT NULL,
        created_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
    );
END;
GO

IF OBJECT_ID('dbo.sv_entity_relationships', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.sv_entity_relationships (
        relationship_id BIGINT IDENTITY(1,1) PRIMARY KEY,
        source_entity_id BIGINT NOT NULL,
        target_entity_id BIGINT NOT NULL,
        relationship_type NVARCHAR(200) NOT NULL,
        evidence NVARCHAR(MAX) NULL,
        confidence FLOAT NULL,
        reviewed BIT NOT NULL DEFAULT 0,
        created_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),

        CONSTRAINT FK_sv_rel_source
            FOREIGN KEY (source_entity_id)
            REFERENCES dbo.sv_data_entities(entity_id),

        CONSTRAINT FK_sv_rel_target
            FOREIGN KEY (target_entity_id)
            REFERENCES dbo.sv_data_entities(entity_id)
    );
END;
GO

CREATE INDEX IX_sv_messages_conversation
ON dbo.sv_conversation_messages(conversation_id, message_id);
GO

CREATE INDEX IX_sv_files_conversation
ON dbo.sv_uploaded_files(conversation_id, uploaded_at);
GO